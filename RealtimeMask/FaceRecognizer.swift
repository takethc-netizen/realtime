import UIKit
import onnxruntime_objc
import simd

struct RegistrationSampleRecord: Codable {
    var alignedFaceBase64: String
    var qualityScore: Float?
    var structureDescriptor: [Float]?
}

// 登録者データ
struct PersonData: Codable {
    var embeddings: [[Float]]
    var isEnabled: Bool
    var assignedMaskName: String?
    var previewImageBase64: String?
    var registrationSamples: [RegistrationSampleRecord]
    var customMaskImageBase64: String?
    
    enum CodingKeys: String, CodingKey {
        case embeddings
        case isEnabled
        case assignedMaskName
        case previewImageBase64
        case registrationSamples
        case registrationSampleImageBase64List
        case customMaskImageBase64
    }
    
    init(
        embeddings: [[Float]] = [],
        isEnabled: Bool = true,
        assignedMaskName: String? = nil,
        previewImageBase64: String? = nil,
        registrationSamples: [RegistrationSampleRecord] = [],
        customMaskImageBase64: String? = nil
    ) {
        self.embeddings = embeddings
        self.isEnabled = isEnabled
        self.assignedMaskName = assignedMaskName
        self.previewImageBase64 = previewImageBase64
        self.registrationSamples = registrationSamples
        self.customMaskImageBase64 = customMaskImageBase64
    }
    
    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        embeddings = try container.decodeIfPresent([[Float]].self, forKey: .embeddings) ?? []
        isEnabled = try container.decodeIfPresent(Bool.self, forKey: .isEnabled) ?? true
        assignedMaskName = try container.decodeIfPresent(String.self, forKey: .assignedMaskName)
        previewImageBase64 = try container.decodeIfPresent(String.self, forKey: .previewImageBase64)
        if let decodedSamples = try container.decodeIfPresent([RegistrationSampleRecord].self, forKey: .registrationSamples) {
            registrationSamples = decodedSamples
        } else {
            let legacySampleImages = try container.decodeIfPresent([String].self, forKey: .registrationSampleImageBase64List) ?? []
            registrationSamples = legacySampleImages.map {
                RegistrationSampleRecord(alignedFaceBase64: $0, qualityScore: nil)
            }
        }
        customMaskImageBase64 = try container.decodeIfPresent(String.self, forKey: .customMaskImageBase64)
    }
    
    func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(embeddings, forKey: .embeddings)
        try container.encode(isEnabled, forKey: .isEnabled)
        try container.encodeIfPresent(assignedMaskName, forKey: .assignedMaskName)
        try container.encodeIfPresent(previewImageBase64, forKey: .previewImageBase64)
        try container.encode(registrationSamples, forKey: .registrationSamples)
        try container.encodeIfPresent(customMaskImageBase64, forKey: .customMaskImageBase64)
    }
}

class FaceRecognizer: ObservableObject {
    struct RegistrationSampleDisplay {
        let image: UIImage
        let qualityScore: Float?
    }

    struct PreparedFace {
        let alignedFace: UIImage
        let samplePreview: UIImage
        let localizedLandmarks5: [CGPoint]
        let cropRect: CGRect
    }
    
    private var session: ORTSession?
    private var env: ORTEnv?
    private var modelInputName = "input.1"
    private var modelOutputName = "683"
    
    @Published var database: [String: PersonData] = [:]
    @Published private(set) var measuredEmbeddingDimension: Int = 0
    
    private var previewImageCache: [String: UIImage] = [:]
    private var registrationSampleCache: [String: [RegistrationSampleDisplay]] = [:]
    private var customMaskImageCache: [String: UIImage] = [:]
    
    private let arcfaceRef: [CGPoint] = [
        CGPoint(x: 38.2946, y: 51.6963),
        CGPoint(x: 73.5318, y: 51.5014),
        CGPoint(x: 56.0252, y: 71.7366),
        CGPoint(x: 41.5493, y: 92.3655),
        CGPoint(x: 70.7299, y: 92.2041)
    ]
    private let faceCropExpansion: CGFloat = 1.55
    private let faceCropVerticalOffsetRatio: CGFloat = 0.08
    private let rigidStructureIndices = Array(
        Set(
            FaceLandmarker.noseIndices
            + FaceLandmarker.leftEyebrowIndices
            + FaceLandmarker.rightEyebrowIndices
            + [33, 133, 362, 263]
        )
    ).sorted()
    
    init() {
        setupONNX()
        loadDatabase()
    }
    
    private func setupONNX() {
        guard let modelPath = Bundle.main.path(forResource: "w600k_r50", ofType: "onnx") else {
            print("❌ Error: w600k_r50.onnx not found in bundle")
            return
        }
        print("✅ Loading model from: \(modelPath)")
        
        do {
            env = try ORTEnv(loggingLevel: .warning)
            let options = try ORTSessionOptions()
            session = try ORTSession(env: env!, modelPath: modelPath, sessionOptions: options)
            
            let inputNames = try session!.inputNames()
            let outputNames = try session!.outputNames()
            if let firstInput = inputNames.first {
                modelInputName = firstInput
            }
            if let firstOutput = outputNames.first {
                modelOutputName = firstOutput
            }
            print("✅ Input names: \(inputNames)")
            print("✅ Output names: \(outputNames)")
        } catch {
            print("❌ Error creating ONNX session: \(error)")
        }
    }
    
    func alignFace(image: UIImage, landmarks5: [CGPoint]) -> UIImage? {
        guard landmarks5.count == 5 else {
            print("❌ Need 5 landmarks for alignment")
            return nil
        }
        
        guard let cgImage = image.cgImage else {
            print("❌ Failed to get CGImage for alignment")
            return nil
        }
        
        let transform = estimateSimilarityTransform(src: landmarks5, dst: arcfaceRef)
        
        let width = 112
        let height = 112
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGBitmapInfo.byteOrder32Big.union(.init(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue))
        
        guard let context = CGContext(
            data: nil,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: width * 4,
            space: colorSpace,
            bitmapInfo: bitmapInfo.rawValue
        ) else {
            print("❌ Failed to create CGContext")
            return nil
        }
        
        let affine = CGAffineTransform(
            a: CGFloat(transform[0][0]),
            b: CGFloat(transform[1][0]),
            c: CGFloat(transform[0][1]),
            d: CGFloat(transform[1][1]),
            tx: CGFloat(transform[0][2]),
            ty: CGFloat(transform[1][2])
        )
        
        context.concatenate(affine)
        context.draw(cgImage, in: CGRect(x: 0, y: 0, width: cgImage.width, height: cgImage.height))
        
        guard let outputCG = context.makeImage() else {
            print("❌ Failed to make aligned image")
            return nil
        }
        
        return UIImage(cgImage: outputCG)
    }
    
    func prepareFace(
        image: UIImage,
        boundingBox: CGRect,
        landmarks5: [CGPoint]
    ) -> PreparedFace? {
        guard let cropRect = expandedSquareCropRect(for: boundingBox, in: image.size),
              let croppedFace = cropImage(image, to: cropRect) else {
            print("❌ Failed to crop face region from detected bounding box")
            return nil
        }
        
        let localizedLandmarks5 = landmarks5.map { point in
            CGPoint(x: point.x - cropRect.minX, y: point.y - cropRect.minY)
        }
        
        guard let alignedFace = alignFace(image: croppedFace, landmarks5: localizedLandmarks5) else {
            print("❌ Failed to align cropped face")
            return nil
        }
        
        return PreparedFace(
            alignedFace: alignedFace,
            samplePreview: croppedFace,
            localizedLandmarks5: localizedLandmarks5,
            cropRect: cropRect
        )
    }
    
    private func estimateSimilarityTransform(src: [CGPoint], dst: [CGPoint]) -> [[Float]] {
        guard src.count == dst.count, src.count >= 2 else {
            return [[1, 0, 0], [0, 1, 0]]
        }
        
        let count = Double(src.count)
        let srcMeanX = src.reduce(0.0) { $0 + Double($1.x) } / count
        let srcMeanY = src.reduce(0.0) { $0 + Double($1.y) } / count
        let dstMeanX = dst.reduce(0.0) { $0 + Double($1.x) } / count
        let dstMeanY = dst.reduce(0.0) { $0 + Double($1.y) } / count
        
        var numeratorA = 0.0
        var numeratorB = 0.0
        var denominator = 0.0
        
        for index in src.indices {
            let sx = Double(src[index].x) - srcMeanX
            let sy = Double(src[index].y) - srcMeanY
            let dx = Double(dst[index].x) - dstMeanX
            let dy = Double(dst[index].y) - dstMeanY
            
            numeratorA += dx * sx + dy * sy
            numeratorB += dy * sx - dx * sy
            denominator += sx * sx + sy * sy
        }
        
        guard denominator > 1e-10 else {
            return [[1, 0, 0], [0, 1, 0]]
        }
        
        let a = numeratorA / denominator
        let b = numeratorB / denominator
        let tx = dstMeanX - a * srcMeanX + b * srcMeanY
        let ty = dstMeanY - b * srcMeanX - a * srcMeanY
        
        return [
            [Float(a), Float(-b), Float(tx)],
            [Float(b), Float(a), Float(ty)]
        ]
    }
    
    func extractEmbedding(alignedFace: UIImage) -> [Float]? {
        guard let session = session else {
            print("❌ ONNX session not initialized")
            return nil
        }
        
        guard let inputData = preprocessImage(alignedFace) else {
            print("❌ Failed to preprocess image")
            return nil
        }
        
        do {
            let inputShape: [NSNumber] = [1, 3, 112, 112]
            let inputTensor = try ORTValue(
                tensorData: NSMutableData(data: Data(bytes: inputData, count: inputData.count * 4)),
                elementType: .float,
                shape: inputShape
            )
            
            let outputs = try session.run(
                withInputs: [modelInputName: inputTensor],
                outputNames: [modelOutputName],
                runOptions: nil
            )
            
            guard let outputTensor = outputs[modelOutputName] else {
                print("❌ No output tensor")
                return nil
            }
            
            let outputData = try outputTensor.tensorData() as Data
            guard outputData.count % MemoryLayout<Float>.size == 0 else {
                print("❌ Unexpected tensor byte count: \(outputData.count)")
                return nil
            }
            
            let measuredDimension = outputData.count / MemoryLayout<Float>.size
            if let tensorInfo = try? outputTensor.tensorTypeAndShapeInfo() {
                let shape = tensorInfo.shape.map(\.intValue).filter { $0 > 0 }
                let shapeElementCount = shape.isEmpty ? measuredDimension : shape.reduce(1, *)
                guard shapeElementCount == measuredDimension else {
                    print("❌ Tensor shape/data mismatch: shape=\(tensorInfo.shape), dataCount=\(measuredDimension)")
                    return nil
                }
            }
            
            updateMeasuredEmbeddingDimension(measuredDimension)
            
            var embedding = [Float](repeating: 0, count: measuredDimension)
            outputData.withUnsafeBytes { ptr in
                let floatPtr = ptr.bindMemory(to: Float.self)
                for index in 0..<measuredDimension {
                    embedding[index] = floatPtr[index]
                }
            }
            
            let norm = sqrt(embedding.reduce(0) { $0 + $1 * $1 })
            if norm > 0 {
                embedding = embedding.map { $0 / norm }
            }
            
            return embedding
        } catch {
            print("❌ ONNX inference error: \(error)")
            return nil
        }
    }
    
    private func preprocessImage(_ image: UIImage) -> [Float]? {
        let size = CGSize(width: 112, height: 112)
        
        UIGraphicsBeginImageContextWithOptions(size, true, 1.0)
        image.draw(in: CGRect(origin: .zero, size: size))
        guard let resized = UIGraphicsGetImageFromCurrentImageContext() else {
            UIGraphicsEndImageContext()
            return nil
        }
        UIGraphicsEndImageContext()
        
        guard let cgImage = resized.cgImage else { return nil }
        
        let width = cgImage.width
        let height = cgImage.height
        let bytesPerPixel = 4
        let bytesPerRow = bytesPerPixel * width
        let bitmapInfo = CGBitmapInfo.byteOrder32Big.union(.init(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue))
        
        var pixelData = [UInt8](repeating: 0, count: width * height * bytesPerPixel)
        
        guard let context = CGContext(
            data: &pixelData,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: bytesPerRow,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: bitmapInfo.rawValue
        ) else { return nil }
        
        context.draw(cgImage, in: CGRect(x: 0, y: 0, width: width, height: height))
        
        var result = [Float](repeating: 0, count: 3 * 112 * 112)
        
        for h in 0..<112 {
            for w in 0..<112 {
                let pixelIndex = (h * width + w) * bytesPerPixel
                let r = Float(pixelData[pixelIndex])
                let g = Float(pixelData[pixelIndex + 1])
                let b = Float(pixelData[pixelIndex + 2])
                
                result[0 * 112 * 112 + h * 112 + w] = (b - 127.5) / 127.5
                result[1 * 112 * 112 + h * 112 + w] = (g - 127.5) / 127.5
                result[2 * 112 * 112 + h * 112 + w] = (r - 127.5) / 127.5
            }
        }
        
        return result
    }
    
    private func expandedSquareCropRect(for boundingBox: CGRect, in imageSize: CGSize) -> CGRect? {
        guard imageSize.width > 0, imageSize.height > 0,
              boundingBox.width > 0, boundingBox.height > 0 else {
            return nil
        }
        
        let maxSide = min(imageSize.width, imageSize.height)
        let side = min(maxSide, max(boundingBox.width, boundingBox.height) * faceCropExpansion)
        guard side > 1 else { return nil }
        
        var centerX = boundingBox.midX
        var centerY = boundingBox.midY - boundingBox.height * faceCropVerticalOffsetRatio
        let halfSide = side / 2
        
        centerX = min(max(centerX, halfSide), imageSize.width - halfSide)
        centerY = min(max(centerY, halfSide), imageSize.height - halfSide)
        
        let rect = CGRect(
            x: centerX - halfSide,
            y: centerY - halfSide,
            width: side,
            height: side
        ).integral
        
        let imageBounds = CGRect(origin: .zero, size: imageSize)
        let clipped = rect.intersection(imageBounds)
        guard !clipped.isNull, clipped.width > 1, clipped.height > 1 else {
            return nil
        }
        
        return clipped
    }
    
    private func cropImage(_ image: UIImage, to rect: CGRect) -> UIImage? {
        guard let cgImage = image.cgImage else {
            return nil
        }
        
        let scaleX = CGFloat(cgImage.width) / max(image.size.width, 1)
        let scaleY = CGFloat(cgImage.height) / max(image.size.height, 1)
        let pixelRect = CGRect(
            x: rect.minX * scaleX,
            y: rect.minY * scaleY,
            width: rect.width * scaleX,
            height: rect.height * scaleY
        ).integral
        
        guard let cropped = cgImage.cropping(to: pixelRect) else {
            return nil
        }
        
        return UIImage(cgImage: cropped, scale: image.scale, orientation: image.imageOrientation)
    }
    
    func qualityScore(alignedFace: UIImage, landmarks5: [CGPoint]) -> Float {
        let frontal = frontalnessScore(landmarks5)
        let imageScore = imageQualityScore(alignedFace) ?? 0.55
        return clamp01(frontal * 0.55 + imageScore * 0.45)
    }
    
    func curateEnrollmentEmbeddings(_ embeddings: [[Float]]) -> [[Float]] {
        curateEnrollmentIndices(for: embeddings).map { embeddings[$0] }
    }
    
    func curateEnrollmentIndices(for embeddings: [[Float]], maxEmbeddings: Int = 16) -> [Int] {
        guard embeddings.count > 4, let centroid = centroidEmbedding(from: embeddings) else {
            return Array(embeddings.indices.prefix(maxEmbeddings))
        }
        
        let scored = embeddings.enumerated().map { index, embedding in
            (index: index, score: cosineSimilarity(embedding, centroid))
        }
        .sorted { $0.score > $1.score }
        
        let mean = scored.reduce(0) { $0 + $1.score } / Float(scored.count)
        let variance = scored.reduce(0) { partial, item in
            let diff = item.score - mean
            return partial + diff * diff
        } / Float(scored.count)
        let stddev = sqrt(variance)
        let cutoff = max(0.35, mean - max(0.015, stddev * 1.2))
        
        var filtered = scored.filter { $0.score >= cutoff }
        if filtered.count < min(4, scored.count) {
            filtered = Array(scored.prefix(min(4, scored.count)))
        }
        
        let curatedIndices = Array(filtered.prefix(maxEmbeddings)).map(\.index)
        print("ℹ️ Curated enrollment embeddings: \(embeddings.count) -> \(curatedIndices.count)")
        return curatedIndices
    }
    
    func recognize(embedding: [Float], sampleQuality: Float = 1.0, baseThreshold: Float = 0.50, marginThreshold: Float = 0.10) -> (name: String, similarity: Float) {
        struct Candidate {
            let name: String
            let score: Float
            let requiredScore: Float
            let topScore: Float
            let supportCount: Int
            let requiredSupportCount: Int
            let supportRatio: Float
            let requiredSupportRatio: Float
        }
        
        let clampedQuality = clamp01(sampleQuality)
        var candidates: [Candidate] = []
        
        for (name, data) in database {
            guard data.isEnabled, !data.embeddings.isEmpty else { continue }
            
            let scores = data.embeddings.map { cosineSimilarity(embedding, $0) }
            let sorted = scores.sorted(by: >)
            let topScore = sorted.first ?? 0
            let k = min(3, sorted.count)
            let topKAvg = sorted.prefix(k).reduce(0, +) / Float(k)
            let centroidScore = centroidEmbedding(from: data.embeddings).map {
                cosineSimilarity(embedding, $0)
            } ?? topKAvg
            let fusedScore = centroidScore * 0.50 + topKAvg * 0.30 + topScore * 0.20
            let cohesion = enrollmentCohesion(data.embeddings)
            let supportFloor = max(0.52, centroidScore - 0.03)
            let supportCount = scores.filter { $0 >= supportFloor }.count
            let supportRatio = Float(supportCount) / Float(scores.count)
            let requiredSupportCount = data.embeddings.count >= 8 ? 2 : 1
            let requiredSupportRatio: Float = data.embeddings.count >= 8 ? 0.18 : 0.0
            let requiredScore = baseThreshold
                + (1.0 - clampedQuality) * 0.12
                + max(0, 0.93 - cohesion) * 0.25
            
            candidates.append(Candidate(
                name: name,
                score: fusedScore,
                requiredScore: requiredScore,
                topScore: topScore,
                supportCount: supportCount,
                requiredSupportCount: requiredSupportCount,
                supportRatio: supportRatio,
                requiredSupportRatio: requiredSupportRatio
            ))
        }
        
        let ranked = candidates.sorted { $0.score > $1.score }
        guard let first = ranked.first else {
            return ("Unknown", 0.0)
        }
        
        let secondBestScore = ranked.count > 1 ? ranked[1].score : 0.0
        let margin = first.score - secondBestScore
        let requiredMargin = marginThreshold + max(0, 0.70 - clampedQuality) * 0.07
        
        if first.supportCount < first.requiredSupportCount {
            print("❌ Rejected: supportCount \(first.supportCount) < required \(first.requiredSupportCount)")
            return ("Unknown", first.score)
        }
        
        if first.supportRatio < first.requiredSupportRatio {
            print("❌ Rejected: supportRatio \(first.supportRatio) < required \(first.requiredSupportRatio)")
            return ("Unknown", first.score)
        }
        
        if first.score < first.requiredScore {
            print("❌ Rejected: score \(first.score) < required \(first.requiredScore)")
            return ("Unknown", first.score)
        }
        
        if first.topScore < first.requiredScore + 0.02 {
            print("❌ Rejected: topScore \(first.topScore) is not strong enough")
            return ("Unknown", first.score)
        }
        
        if ranked.count > 1 && margin < requiredMargin {
            print("❌ Rejected: margin \(margin) < requiredMargin \(requiredMargin)")
            print("   1st: \(first.name) = \(first.score), 2nd: \(ranked[1].name) = \(secondBestScore)")
            return ("Unknown", first.score)
        }
        
        return (first.name, first.score)
    }
    
    func extractStructureDescriptor(from landmarks3D: [SIMD3<Float>]) -> [Float]? {
        guard landmarks3D.count >= 468 else { return nil }
        guard let leftEyeCenter = meanPoint(for: [33, 133], in: landmarks3D),
              let rightEyeCenter = meanPoint(for: [362, 263], in: landmarks3D),
              let eyebrowCenter = meanPoint(
                for: FaceLandmarker.leftEyebrowIndices + FaceLandmarker.rightEyebrowIndices,
                in: landmarks3D
              ) else {
            return nil
        }
        
        let noseBridge = landmarks3D[168]
        let noseTip = landmarks3D[1]
        let eyeVector = rightEyeCenter - leftEyeCenter
        let eyeDistance = simd_length(eyeVector)
        guard eyeDistance > 1e-5 else { return nil }
        
        let xAxis = simd_normalize(eyeVector)
        var yCandidate = eyebrowCenter - noseTip
        if simd_length(yCandidate) <= 1e-5 {
            yCandidate = noseBridge - noseTip
        }
        
        var zAxis = simd_cross(xAxis, yCandidate)
        guard simd_length(zAxis) > 1e-5 else { return nil }
        zAxis = simd_normalize(zAxis)
        let yAxis = simd_normalize(simd_cross(zAxis, xAxis))
        guard simd_length(yAxis) > 1e-5 else { return nil }
        
        let origin = (leftEyeCenter + rightEyeCenter + noseBridge) / 3
        var descriptor: [Float] = []
        descriptor.reserveCapacity(rigidStructureIndices.count * 3)
        
        for index in rigidStructureIndices {
            guard index < landmarks3D.count else { continue }
            let delta = (landmarks3D[index] - origin) / eyeDistance
            descriptor.append(simd_dot(delta, xAxis))
            descriptor.append(simd_dot(delta, yAxis))
            descriptor.append(simd_dot(delta, zAxis))
        }
        
        return descriptor.count == rigidStructureIndices.count * 3 ? descriptor : nil
    }
    
    func recognizeStructure(
        descriptor: [Float],
        sampleQuality: Float = 1.0,
        baseThreshold: Float = 0.68,
        marginThreshold: Float = 0.07
    ) -> (name: String, similarity: Float) {
        struct Candidate {
            let name: String
            let score: Float
            let requiredScore: Float
            let topScore: Float
            let supportCount: Int
            let requiredSupportCount: Int
            let supportRatio: Float
            let requiredSupportRatio: Float
        }
        
        let clampedQuality = clamp01(sampleQuality)
        var candidates: [Candidate] = []
        
        for (name, data) in database {
            let structureDescriptors = data.registrationSamples.compactMap(\.structureDescriptor)
            guard data.isEnabled, !structureDescriptors.isEmpty else { continue }
            
            let stats = structureStats(for: descriptor, against: structureDescriptors)
            let cohesion = structureCohesion(structureDescriptors)
            let requiredSupportCount = structureDescriptors.count >= 8 ? 2 : 1
            let requiredSupportRatio: Float = structureDescriptors.count >= 8 ? 0.18 : 0.0
            let requiredScore = baseThreshold
                + (1.0 - clampedQuality) * 0.10
                + max(0, 0.92 - cohesion) * 0.18
            
            candidates.append(Candidate(
                name: name,
                score: stats.score,
                requiredScore: requiredScore,
                topScore: stats.topScore,
                supportCount: stats.supportCount,
                requiredSupportCount: requiredSupportCount,
                supportRatio: stats.supportRatio,
                requiredSupportRatio: requiredSupportRatio
            ))
        }
        
        let ranked = candidates.sorted { $0.score > $1.score }
        guard let first = ranked.first else {
            return ("Unknown", 0.0)
        }
        
        let secondBestScore = ranked.count > 1 ? ranked[1].score : 0.0
        let margin = first.score - secondBestScore
        let requiredMargin = marginThreshold + max(0, 0.72 - clampedQuality) * 0.06
        
        if first.supportCount < first.requiredSupportCount {
            return ("Unknown", first.score)
        }
        
        if first.supportRatio < first.requiredSupportRatio {
            return ("Unknown", first.score)
        }
        
        if first.score < first.requiredScore {
            return ("Unknown", first.score)
        }
        
        if first.topScore < first.requiredScore + 0.03 {
            return ("Unknown", first.score)
        }
        
        if ranked.count > 1 && margin < requiredMargin {
            return ("Unknown", first.score)
        }
        
        return (first.name, first.score)
    }
    
    func recognizeHybrid(
        embedding: [Float],
        structureDescriptor: [Float],
        sampleQuality: Float = 1.0,
        baseThreshold: Float = 0.58,
        marginThreshold: Float = 0.08
    ) -> (name: String, similarity: Float) {
        struct Candidate {
            let name: String
            let score: Float
            let requiredScore: Float
            let topScore: Float
            let embeddingPass: Bool
            let structurePass: Bool
        }
        
        let clampedQuality = clamp01(sampleQuality)
        var candidates: [Candidate] = []
        
        for (name, data) in database {
            guard data.isEnabled, !data.embeddings.isEmpty else { continue }
            let structureDescriptors = data.registrationSamples.compactMap(\.structureDescriptor)
            guard !structureDescriptors.isEmpty else { continue }
            
            let embeddingStats = embeddingStats(for: embedding, against: data.embeddings)
            let structureStats = structureStats(for: structureDescriptor, against: structureDescriptors)
            let embeddingRequiredScore = 0.50
                + (1.0 - clampedQuality) * 0.12
                + max(0, 0.93 - enrollmentCohesion(data.embeddings)) * 0.25
            let structureRequiredScore = 0.68
                + (1.0 - clampedQuality) * 0.10
                + max(0, 0.92 - structureCohesion(structureDescriptors)) * 0.18
            let embeddingPass = embeddingStats.score >= embeddingRequiredScore
                && embeddingStats.topScore >= embeddingRequiredScore + 0.02
            let structurePass = structureStats.score >= structureRequiredScore
                && structureStats.topScore >= structureRequiredScore + 0.03
            let fusedScore = embeddingStats.score * 0.62 + structureStats.score * 0.38
            let fusedTopScore = embeddingStats.topScore * 0.55 + structureStats.topScore * 0.45
            let requiredScore = baseThreshold
                + (1.0 - clampedQuality) * 0.10
            
            candidates.append(Candidate(
                name: name,
                score: fusedScore,
                requiredScore: requiredScore,
                topScore: fusedTopScore,
                embeddingPass: embeddingPass,
                structurePass: structurePass
            ))
        }
        
        let ranked = candidates.sorted { $0.score > $1.score }
        guard let first = ranked.first else {
            return ("Unknown", 0.0)
        }
        
        let secondBestScore = ranked.count > 1 ? ranked[1].score : 0.0
        let margin = first.score - secondBestScore
        let requiredMargin = marginThreshold + max(0, 0.72 - clampedQuality) * 0.05
        
        guard first.embeddingPass, first.structurePass else {
            return ("Unknown", first.score)
        }
        
        if first.score < first.requiredScore {
            return ("Unknown", first.score)
        }
        
        if first.topScore < first.requiredScore + 0.02 {
            return ("Unknown", first.score)
        }
        
        if ranked.count > 1 && margin < requiredMargin {
            return ("Unknown", first.score)
        }
        
        return (first.name, first.score)
    }
    
    func similarity(_ lhs: [Float], _ rhs: [Float]) -> Float {
        cosineSimilarity(lhs, rhs)
    }
    
    private func cosineSimilarity(_ lhs: [Float], _ rhs: [Float]) -> Float {
        guard lhs.count == rhs.count else { return 0 }
        var dot: Float = 0
        for index in 0..<lhs.count {
            dot += lhs[index] * rhs[index]
        }
        return dot
    }
    
    private func centroidEmbedding(from embeddings: [[Float]]) -> [Float]? {
        guard let first = embeddings.first else { return nil }
        var centroid = [Float](repeating: 0, count: first.count)
        
        for embedding in embeddings {
            guard embedding.count == centroid.count else { return nil }
            for index in embedding.indices {
                centroid[index] += embedding[index]
            }
        }
        
        let count = Float(embeddings.count)
        centroid = centroid.map { $0 / count }
        let norm = sqrt(centroid.reduce(0) { $0 + $1 * $1 })
        guard norm > 0 else { return nil }
        return centroid.map { $0 / norm }
    }
    
    private func enrollmentCohesion(_ embeddings: [[Float]]) -> Float {
        guard embeddings.count > 1, let centroid = centroidEmbedding(from: embeddings) else {
            return 0.95
        }
        
        let score = embeddings.map { cosineSimilarity($0, centroid) }.reduce(0, +) / Float(embeddings.count)
        return clamp01(score)
    }
    
    private func frontalnessScore(_ landmarks5: [CGPoint]) -> Float {
        guard landmarks5.count == 5 else { return 0.5 }
        
        let leftEye = landmarks5[0]
        let rightEye = landmarks5[1]
        let nose = landmarks5[2]
        let leftMouth = landmarks5[3]
        let rightMouth = landmarks5[4]
        
        let eyeBalance = symmetryScore(
            distance(leftEye, nose),
            distance(rightEye, nose)
        )
        let mouthBalance = symmetryScore(
            distance(leftMouth, nose),
            distance(rightMouth, nose)
        )
        let roll = abs(atan2(rightEye.y - leftEye.y, rightEye.x - leftEye.x))
        let rollScore = clamp01(1.0 - Float(roll / (.pi / 6.0)))
        
        return clamp01(eyeBalance * 0.45 + mouthBalance * 0.45 + rollScore * 0.10)
    }
    
    private func imageQualityScore(_ image: UIImage) -> Float? {
        guard let metrics = imageMetrics(image) else { return nil }
        
        let brightnessScore = clamp01(1.0 - abs(metrics.mean - 128.0) / 90.0)
        let contrastScore = clamp01(metrics.stddev / 48.0)
        let sharpnessScore = clamp01((metrics.gradient - 3.0) / 12.0)
        
        return clamp01(brightnessScore * 0.25 + contrastScore * 0.20 + sharpnessScore * 0.55)
    }
    
    private func imageMetrics(_ image: UIImage) -> (mean: Float, stddev: Float, gradient: Float)? {
        let targetSize = CGSize(width: 112, height: 112)
        UIGraphicsBeginImageContextWithOptions(targetSize, true, 1.0)
        defer { UIGraphicsEndImageContext() }
        
        image.draw(in: CGRect(origin: .zero, size: targetSize))
        guard let resized = UIGraphicsGetImageFromCurrentImageContext(),
              let cgImage = resized.cgImage else {
            return nil
        }
        
        let width = cgImage.width
        let height = cgImage.height
        let bytesPerPixel = 4
        let bytesPerRow = width * bytesPerPixel
        let bitmapInfo = CGBitmapInfo.byteOrder32Big.union(.init(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue))
        
        var pixelData = [UInt8](repeating: 0, count: width * height * bytesPerPixel)
        
        guard let context = CGContext(
            data: &pixelData,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: bytesPerRow,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: bitmapInfo.rawValue
        ) else {
            return nil
        }
        
        context.draw(cgImage, in: CGRect(x: 0, y: 0, width: width, height: height))
        
        let pixelCount = width * height
        var luma = [Float](repeating: 0, count: pixelCount)
        var sum: Float = 0
        
        for index in 0..<pixelCount {
            let pixelOffset = index * bytesPerPixel
            let r = Float(pixelData[pixelOffset])
            let g = Float(pixelData[pixelOffset + 1])
            let b = Float(pixelData[pixelOffset + 2])
            let value = r * 0.299 + g * 0.587 + b * 0.114
            luma[index] = value
            sum += value
        }
        
        let mean = sum / Float(pixelCount)
        let variance = luma.reduce(0) { partial, value in
            let diff = value - mean
            return partial + diff * diff
        } / Float(pixelCount)
        let stddev = sqrt(variance)
        
        var gradientSum: Float = 0
        var gradientCount = 0
        for y in 1..<height {
            for x in 1..<width {
                let index = y * width + x
                let gx = abs(luma[index] - luma[index - 1])
                let gy = abs(luma[index] - luma[index - width])
                gradientSum += gx + gy
                gradientCount += 2
            }
        }
        
        let gradient = gradientCount > 0 ? gradientSum / Float(gradientCount) : 0
        return (mean: mean, stddev: stddev, gradient: gradient)
    }
    
    private func symmetryScore(_ lhs: CGFloat, _ rhs: CGFloat) -> Float {
        let maxValue = max(lhs, rhs)
        guard maxValue > 0 else { return 0 }
        return clamp01(Float(min(lhs, rhs) / maxValue))
    }
    
    private func distance(_ lhs: CGPoint, _ rhs: CGPoint) -> CGFloat {
        hypot(lhs.x - rhs.x, lhs.y - rhs.y)
    }
    
    private func clamp01(_ value: Float) -> Float {
        min(max(value, 0), 1)
    }
    
    private func meanPoint(for indices: [Int], in landmarks3D: [SIMD3<Float>]) -> SIMD3<Float>? {
        let validIndices = indices.filter { $0 >= 0 && $0 < landmarks3D.count }
        guard !validIndices.isEmpty else { return nil }
        
        let total = validIndices.reduce(SIMD3<Float>(repeating: 0)) { partial, index in
            partial + landmarks3D[index]
        }
        return total / Float(validIndices.count)
    }
    
    private func embeddingStats(for embedding: [Float], against samples: [[Float]]) -> (score: Float, topScore: Float, supportCount: Int, supportRatio: Float) {
        let scores = samples.map { cosineSimilarity(embedding, $0) }
        let sorted = scores.sorted(by: >)
        let topScore = sorted.first ?? 0
        let k = min(3, sorted.count)
        let topKAvg = sorted.prefix(k).reduce(0, +) / Float(k)
        let centroidScore = centroidEmbedding(from: samples).map {
            cosineSimilarity(embedding, $0)
        } ?? topKAvg
        let fusedScore = centroidScore * 0.50 + topKAvg * 0.30 + topScore * 0.20
        let supportFloor = max(0.52, centroidScore - 0.03)
        let supportCount = scores.filter { $0 >= supportFloor }.count
        let supportRatio = Float(supportCount) / Float(max(samples.count, 1))
        return (fusedScore, topScore, supportCount, supportRatio)
    }
    
    private func structureStats(for descriptor: [Float], against samples: [[Float]]) -> (score: Float, topScore: Float, supportCount: Int, supportRatio: Float) {
        let scores = samples.map { structureSimilarity(descriptor, $0) }
        let sorted = scores.sorted(by: >)
        let topScore = sorted.first ?? 0
        let k = min(3, sorted.count)
        let topKAvg = sorted.prefix(k).reduce(0, +) / Float(k)
        let fusedScore = topKAvg * 0.65 + topScore * 0.35
        let supportFloor = max(0.58, topKAvg - 0.05)
        let supportCount = scores.filter { $0 >= supportFloor }.count
        let supportRatio = Float(supportCount) / Float(max(samples.count, 1))
        return (fusedScore, topScore, supportCount, supportRatio)
    }
    
    private func structureSimilarity(_ lhs: [Float], _ rhs: [Float]) -> Float {
        guard lhs.count == rhs.count, lhs.count % 3 == 0, !lhs.isEmpty else { return 0 }
        
        let pointCount = lhs.count / 3
        var squaredDistance: Float = 0
        for pointIndex in 0..<pointCount {
            let offset = pointIndex * 3
            let dx = lhs[offset] - rhs[offset]
            let dy = lhs[offset + 1] - rhs[offset + 1]
            let dz = lhs[offset + 2] - rhs[offset + 2]
            squaredDistance += dx * dx + dy * dy + dz * dz
        }
        
        let rmsd = sqrt(squaredDistance / Float(pointCount))
        return clamp01(exp(-rmsd * 5.0))
    }
    
    private func structureCohesion(_ descriptors: [[Float]]) -> Float {
        guard descriptors.count > 1, let meanDescriptor = meanDescriptor(from: descriptors) else {
            return 0.95
        }
        
        let score = descriptors.map { structureSimilarity($0, meanDescriptor) }.reduce(0, +) / Float(descriptors.count)
        return clamp01(score)
    }
    
    private func meanDescriptor(from descriptors: [[Float]]) -> [Float]? {
        guard let first = descriptors.first else { return nil }
        var mean = [Float](repeating: 0, count: first.count)
        
        for descriptor in descriptors {
            guard descriptor.count == mean.count else { return nil }
            for index in descriptor.indices {
                mean[index] += descriptor[index]
            }
        }
        
        let count = Float(descriptors.count)
        return mean.map { $0 / count }
    }
    
    // 新規登録または追加学習
    func register(name: String, embedding: [Float]) {
        if database[name] == nil {
            database[name] = PersonData()
        }
        database[name]?.embeddings.append(embedding)
        saveDatabase()
        print("✅ Registered \(name), total embeddings: \(database[name]?.embeddings.count ?? 0)")
    }
    
    func replaceRegistration(
        name: String,
        embeddings: [[Float]],
        previewImageBase64: String?,
        registrationSamples: [RegistrationSampleRecord]
    ) {
        let isEnabled = database[name]?.isEnabled ?? true
        let assignedMaskName = database[name]?.assignedMaskName
        let customMaskImageBase64 = database[name]?.customMaskImageBase64
        database[name] = PersonData(
            embeddings: embeddings,
            isEnabled: isEnabled,
            assignedMaskName: assignedMaskName,
            previewImageBase64: previewImageBase64,
            registrationSamples: registrationSamples,
            customMaskImageBase64: customMaskImageBase64
        )
        previewImageCache[name] = decodeImage(fromBase64: previewImageBase64)
        registrationSampleCache[name] = decodeRegistrationSamples(registrationSamples)
        saveDatabase()
        
        DispatchQueue.main.async {
            self.objectWillChange.send()
        }
        
        print("✅ Replaced registration for \(name), total embeddings: \(embeddings.count)")
    }
    
    func setAssignedMask(name: String, maskName: String?) {
        guard database[name] != nil else { return }
        database[name]?.assignedMaskName = maskName
        saveDatabase()
        
        DispatchQueue.main.async {
            self.objectWillChange.send()
        }
    }
    
    func assignedMaskName(for name: String) -> String? {
        database[name]?.assignedMaskName
    }
    
    func previewImage(for name: String) -> UIImage? {
        if let cached = previewImageCache[name] {
            return cached
        }
        
        guard let image = decodeImage(fromBase64: database[name]?.previewImageBase64) else {
            return nil
        }
        
        previewImageCache[name] = image
        return image
    }
    
    func registrationSamples(for name: String) -> [RegistrationSampleDisplay] {
        if let cached = registrationSampleCache[name] {
            return cached
        }
        
        let samples = decodeRegistrationSamples(database[name]?.registrationSamples ?? [])
        registrationSampleCache[name] = samples
        return samples
    }
    
    func sampleImages(for name: String) -> [UIImage] {
        registrationSamples(for: name).map(\.image)
    }
    
    func customMaskImage(for name: String) -> UIImage? {
        if let cached = customMaskImageCache[name] {
            return cached
        }
        
        guard let image = decodeImage(fromBase64: database[name]?.customMaskImageBase64) else {
            return nil
        }
        
        customMaskImageCache[name] = image
        return image
    }
    
    func setCustomMaskImage(name: String, image: UIImage) {
        guard database[name] != nil else { return }
        
        let resized = resizedImageForStorage(image, maxDimension: 1024)
        let encoded = resized.pngData()?.base64EncodedString()
            ?? resized.jpegData(compressionQuality: 0.92)?.base64EncodedString()
        database[name]?.customMaskImageBase64 = encoded
        customMaskImageCache[name] = resized
        saveDatabase()
        
        DispatchQueue.main.async {
            self.objectWillChange.send()
        }
    }
    
    func clearCustomMaskImage(name: String) {
        guard database[name] != nil else { return }
        
        database[name]?.customMaskImageBase64 = nil
        customMaskImageCache[name] = nil
        saveDatabase()
        
        DispatchQueue.main.async {
            self.objectWillChange.send()
        }
    }
    
    func prettyPrintedRecord(for name: String) -> String {
        guard let person = database[name] else {
            return "{ }"
        }
        
        struct RecordSummary: Codable {
            let name: String
            let embeddingCount: Int
            let embeddingDimensions: Int
            let isEnabled: Bool
            let assignedMaskName: String?
            let hasPreviewImage: Bool
            let registrationSampleCount: Int
            let qualityScoreCount: Int
            let structureDescriptorCount: Int
            let hasCustomMaskImage: Bool
            let measuredEmbeddingDimension: Int
        }
        
        let summary = RecordSummary(
            name: name,
            embeddingCount: person.embeddings.count,
            embeddingDimensions: person.embeddings.first?.count ?? 0,
            isEnabled: person.isEnabled,
            assignedMaskName: person.assignedMaskName,
            hasPreviewImage: person.previewImageBase64 != nil,
            registrationSampleCount: person.registrationSamples.count,
            qualityScoreCount: person.registrationSamples.filter { $0.qualityScore != nil }.count,
            structureDescriptorCount: person.registrationSamples.filter { $0.structureDescriptor != nil }.count,
            hasCustomMaskImage: person.customMaskImageBase64 != nil,
            measuredEmbeddingDimension: measuredEmbeddingDimension
        )
        
        do {
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            let data = try encoder.encode(summary)
            return String(decoding: data, as: UTF8.self)
        } catch {
            return "{ \"error\": \"\(error.localizedDescription)\" }"
        }
    }
    
    func databasePathString() -> String {
        getDatabasePath().path
    }
    
    // オンオフ切り替え
    func setEnabled(name: String, enabled: Bool) {
        database[name]?.isEnabled = enabled
        saveDatabase()
        
        DispatchQueue.main.async {
            self.objectWillChange.send()
        }
        
        print("ℹ️ \(name) is now \(enabled ? "enabled" : "disabled")")
    }
    
    // 登録者削除
    func deletePerson(name: String) {
        database.removeValue(forKey: name)
        previewImageCache[name] = nil
        registrationSampleCache[name] = nil
        customMaskImageCache[name] = nil
        saveDatabase()
        
        DispatchQueue.main.async {
            self.objectWillChange.send()
        }
        
        print("🗑️ Deleted \(name)")
    }
    
    // 登録者リスト
    func listRegistered() -> [String: Int] {
        var result: [String: Int] = [:]
        for (name, data) in database {
            result[name] = data.embeddings.count
        }
        return result
    }
    
    private func getDatabasePath() -> URL {
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        return docs.appendingPathComponent("face_database.json")
    }
    
    private func saveDatabase() {
        do {
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            let data = try encoder.encode(database)
            try data.write(to: getDatabasePath())
        } catch {
            print("❌ Error saving database: \(error)")
        }
    }
    
    private func loadDatabase() {
        let path = getDatabasePath()
        guard FileManager.default.fileExists(atPath: path.path) else {
            print("ℹ️ No existing database found")
            return
        }
        
        do {
            let data = try Data(contentsOf: path)
            database = try JSONDecoder().decode([String: PersonData].self, from: data)
            previewImageCache.removeAll()
            registrationSampleCache.removeAll()
            customMaskImageCache.removeAll()
            print("✅ Loaded \(database.count) persons from database")
        } catch {
            print("❌ Error loading database: \(error)")
        }
    }
    
    private func decodeImage(fromBase64 base64: String?) -> UIImage? {
        guard let base64,
              let data = Data(base64Encoded: base64) else {
            return nil
        }
        return UIImage(data: data)
    }
    
    private func decodeRegistrationSamples(_ samples: [RegistrationSampleRecord]) -> [RegistrationSampleDisplay] {
        samples.compactMap { sample in
            guard let image = decodeImage(fromBase64: sample.alignedFaceBase64) else {
                return nil
            }
            return RegistrationSampleDisplay(image: image, qualityScore: sample.qualityScore)
        }
    }
    
    private func resizedImageForStorage(_ image: UIImage, maxDimension: CGFloat) -> UIImage {
        let size = image.size
        let longestEdge = max(size.width, size.height)
        guard longestEdge > maxDimension, longestEdge > 0 else {
            return image
        }
        
        let scale = maxDimension / longestEdge
        let targetSize = CGSize(width: size.width * scale, height: size.height * scale)
        
        let renderer = UIGraphicsImageRenderer(size: targetSize)
        return renderer.image { _ in
            image.draw(in: CGRect(origin: .zero, size: targetSize))
        }
    }
    
    private func updateMeasuredEmbeddingDimension(_ dimension: Int) {
        guard dimension > 0, measuredEmbeddingDimension != dimension else { return }
        
        DispatchQueue.main.async {
            self.measuredEmbeddingDimension = dimension
        }
    }
}
