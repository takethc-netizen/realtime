import AVFoundation
import UIKit
import simd

// 表示モード
enum DisplayMode: String, CaseIterable {
    case none = "なし"
    case boundingBox = "ボックス"
    case contour = "輪郭"
    case points = "全点"
    case mesh = "メッシュ"
}

enum RecognitionMode: String, CaseIterable {
    case fivePoint = "5点ベース"
    case structure3D = "3D構造のみ (experimental)"
    case hybrid = "5点 + 3D構造"
    
    var shortLabel: String {
        switch self {
        case .fivePoint:
            return "5点"
        case .structure3D:
            return "3D"
        case .hybrid:
            return "融合"
        }
    }
}

class CameraManager: NSObject, ObservableObject {
    private struct RecognitionSnapshot {
        let name: String
        let similarity: Float
        let boundingBox: CGRect
    }
    
    private struct RegistrationSample {
        let embedding: [Float]
        let structureDescriptor: [Float]
        let alignedFaceBase64: String
        let qualityScore: Float
    }
    
    private struct FaceIdentityState {
        var boundingBox: CGRect
        var candidateName: String?
        var candidateSimilarity: Float
        var candidateStreak: Int
        var confirmedName: String?
        var confirmedSimilarity: Float
        var unknownStreak: Int
        var lockStreak: Int
        var isLocked: Bool
        var velocity: CGVector
        var missingStreak: Int
    }
    
    @Published var currentFrame: UIImage?
    @Published var detectedFaces: [FaceLandmarker.DetectedFace] = []
    @Published var recognitionResults: [(name: String, similarity: Float, boundingBox: CGRect)] = []
    
    @Published var isRegistering = false
    @Published var registrationProgress: Int = 0
    @Published var registrationTotal: Int = 30
    
    // マスク設定
    @Published var isMaskEnabled = true
    @Published var currentMaskName = "blur"
    
    // 表示設定
    @Published var displayMode: DisplayMode = .boundingBox
    @Published var recognitionMode: RecognitionMode = .fivePoint {
        didSet {
            resetRecognitionState()
        }
    }
    
    private let captureSession = AVCaptureSession()
    private let videoOutput = AVCaptureVideoDataOutput()
    private let processingQueue = DispatchQueue(label: "camera.processing")
    
    private let faceLandmarker = FaceLandmarker()
    let faceRecognizer: FaceRecognizer
    private let maskRenderer = MaskRenderer()
    
    private let enrollmentQualityThreshold: Float = 0.55
    private let minimumRecognitionQuality: Float = 0.35
    
    private var isProcessing = false
    
    private var registrationName: String = ""
    private var registrationSamples: [RegistrationSample] = []
    private var bestRegistrationPreviewBase64: String?
    private var bestRegistrationPreviewQuality: Float = 0
    private var registrationFrameCount = 0
    private let registrationInterval = 10
    
    // フレームスキップ用
    private var frameCounter = 0
    private let recognitionInterval = 5
    private let unknownRetentionLimit = 5
    private let trackingRetentionLimit = 5
    private var lastRawRecognitionResults: [RecognitionSnapshot] = []
    private var lastRecognitionResults: [RecognitionSnapshot] = []
    private var identityStates: [FaceIdentityState] = []
    private var lastSmoothedFaces: [FaceLandmarker.DetectedFace] = []
    private var currentInterfaceOrientation: UIInterfaceOrientation = .portrait
    
    init(faceRecognizer: FaceRecognizer = FaceRecognizer()) {
        self.faceRecognizer = faceRecognizer
        super.init()
        currentInterfaceOrientation = activeInterfaceOrientation()
        UIDevice.current.beginGeneratingDeviceOrientationNotifications()
        NotificationCenter.default.addObserver(
            self,
            selector: #selector(handleDeviceOrientationDidChange),
            name: UIDevice.orientationDidChangeNotification,
            object: nil
        )
        setupCamera()
    }
    
    deinit {
        NotificationCenter.default.removeObserver(self)
        UIDevice.current.endGeneratingDeviceOrientationNotifications()
    }
    
    private func setupCamera() {
        captureSession.sessionPreset = .hd1280x720
        
        guard let camera = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .front) else {
            print("❌ Error: No front camera available")
            return
        }
        
        do {
            let input = try AVCaptureDeviceInput(device: camera)
            if captureSession.canAddInput(input) {
                captureSession.addInput(input)
            }
            
            videoOutput.setSampleBufferDelegate(self, queue: processingQueue)
            videoOutput.alwaysDiscardsLateVideoFrames = true
            videoOutput.videoSettings = [
                kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA
            ]
            
            if captureSession.canAddOutput(videoOutput) {
                captureSession.addOutput(videoOutput)
            }
            
            if let connection = videoOutput.connection(with: .video) {
                applyVideoOrientation(to: connection)
            }
            
            print("✅ Camera setup completed")
        } catch {
            print("❌ Error setting up camera: \(error)")
        }
    }
    
    func start() {
        processingQueue.async { [weak self] in
            self?.refreshVideoOrientation()
            self?.captureSession.startRunning()
            print("✅ Camera started")
        }
    }
    
    func stop() {
        processingQueue.async { [weak self] in
            self?.captureSession.stopRunning()
            print("ℹ️ Camera stopped")
        }
    }
    
    func setMaskEnabled(_ enabled: Bool) {
        isMaskEnabled = enabled
    }
    
    func setMask(name: String) {
        currentMaskName = name
        let resolvedMaskName = name == "photo" ? "none" : name
        maskRenderer.setMask(name: resolvedMaskName)
        if name != "none" {
            isMaskEnabled = true
        }
    }
    
    func getAvailableMasks() -> [String] {
        maskRenderer.getAvailableMasks()
    }
    
    func startRegistration(name: String, frameCount: Int = 30) {
        registrationName = name
        registrationSamples = []
        bestRegistrationPreviewBase64 = nil
        bestRegistrationPreviewQuality = 0
        registrationFrameCount = 0
        registrationTotal = frameCount
        registrationProgress = 0
        isRegistering = true
        print("📝 Started registration for: \(name), collecting \(frameCount) frames")
    }
    
    func cancelRegistration() {
        isRegistering = false
        registrationName = ""
        registrationSamples = []
        bestRegistrationPreviewBase64 = nil
        bestRegistrationPreviewQuality = 0
        registrationProgress = 0
        lastSmoothedFaces = []
        print("ℹ️ Registration cancelled")
    }
    
    func listRegistered() -> [String: Int] {
        faceRecognizer.listRegistered()
    }
    
    @objc private func handleDeviceOrientationDidChange() {
        let latestOrientation = activeInterfaceOrientation()
        guard latestOrientation != currentInterfaceOrientation else { return }
        
        currentInterfaceOrientation = latestOrientation
        refreshVideoOrientation()
    }
    
    private func refreshVideoOrientation() {
        guard let connection = videoOutput.connection(with: .video) else { return }
        applyVideoOrientation(to: connection)
    }
    
    private func applyVideoOrientation(to connection: AVCaptureConnection) {
        let interfaceOrientation = currentInterfaceOrientation
        let videoOrientation = captureVideoOrientation(for: interfaceOrientation)
        
        if #available(iOS 17.0, *) {
            let angle = videoRotationAngle(for: videoOrientation)
            if connection.isVideoRotationAngleSupported(angle) {
                connection.videoRotationAngle = angle
            }
        } else if connection.isVideoOrientationSupported {
            connection.videoOrientation = videoOrientation
        }
        
        connection.isVideoMirrored = true
    }
    
    private func captureVideoOrientation(for interfaceOrientation: UIInterfaceOrientation) -> AVCaptureVideoOrientation {
        switch interfaceOrientation {
        case .landscapeLeft:
            return .landscapeLeft
        case .landscapeRight:
            return .landscapeRight
        case .portraitUpsideDown:
            return .portraitUpsideDown
        case .portrait:
            fallthrough
        default:
            return .portrait
        }
    }
    
    private func videoRotationAngle(for videoOrientation: AVCaptureVideoOrientation) -> CGFloat {
        switch videoOrientation {
        case .portrait:
            return 90
        case .portraitUpsideDown:
            return 270
        case .landscapeRight:
            return 0
        case .landscapeLeft:
            return 180
        @unknown default:
            return 90
        }
    }
    
    private func activeInterfaceOrientation() -> UIInterfaceOrientation {
        let activeScene = UIApplication.shared.connectedScenes
            .compactMap { $0 as? UIWindowScene }
            .first { $0.activationState == .foregroundActive }
        
        return activeScene?.interfaceOrientation ?? .portrait
    }
    
    private func resetRecognitionState() {
        lastRawRecognitionResults = []
        lastRecognitionResults = []
        identityStates = []
        lastSmoothedFaces = []
        
        DispatchQueue.main.async { [weak self] in
            self?.recognitionResults = []
        }
    }
}

extension CameraManager: AVCaptureVideoDataOutputSampleBufferDelegate {
    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        guard !isProcessing else { return }
        isProcessing = true
        
        defer { isProcessing = false }
        
        guard var image = imageFromSampleBuffer(sampleBuffer) else { return }
        
        frameCounter += 1
        let timestampInMilliseconds = timestampInMilliseconds(for: sampleBuffer)
        let rawFaces = faceLandmarker.detect(
            image: image,
            timestampInMilliseconds: timestampInMilliseconds
        )
        let faces = smoothedDetectedFaces(current: rawFaces, previous: lastSmoothedFaces)
        lastSmoothedFaces = faces
        
        if isRegistering {
            processRegistrationFrame(image: image, faces: faces)
        }
        
        var results: [(name: String, similarity: Float, boundingBox: CGRect)] = []
        
        if !isRegistering {
            let shouldRecognize = (frameCounter % recognitionInterval == 0)
            
            if shouldRecognize {
                var newRecognitionResults: [RecognitionSnapshot] = []
                
                for face in faces {
                    let recognized: (name: String, similarity: Float)
                    
                    if let landmarks5 = FaceLandmarker.extractFivePoints(from: face.landmarks),
                       let preparedFace = faceRecognizer.prepareFace(
                        image: image,
                        boundingBox: face.boundingBox,
                        landmarks5: landmarks5
                       ),
                       let embedding = faceRecognizer.extractEmbedding(alignedFace: preparedFace.alignedFace) {
                        let quality = faceRecognizer.qualityScore(
                            alignedFace: preparedFace.alignedFace,
                            landmarks5: preparedFace.localizedLandmarks5
                        )
                        
                        if quality < minimumRecognitionQuality {
                            recognized = ("Unknown", 0.0)
                        } else {
                            switch recognitionMode {
                            case .fivePoint:
                                recognized = faceRecognizer.recognize(
                                    embedding: embedding,
                                    sampleQuality: quality
                                )
                                
                            case .structure3D:
                                if let structureDescriptor = faceRecognizer.extractStructureDescriptor(from: face.landmarks3D) {
                                    recognized = faceRecognizer.recognizeStructure(
                                        descriptor: structureDescriptor,
                                        sampleQuality: quality
                                    )
                                } else {
                                    recognized = ("Unknown", 0.0)
                                }
                                
                            case .hybrid:
                                if let structureDescriptor = faceRecognizer.extractStructureDescriptor(from: face.landmarks3D) {
                                    recognized = faceRecognizer.recognizeHybrid(
                                        embedding: embedding,
                                        structureDescriptor: structureDescriptor,
                                        sampleQuality: quality
                                    )
                                } else {
                                    recognized = faceRecognizer.recognize(
                                        embedding: embedding,
                                        sampleQuality: quality
                                    )
                                }
                            }
                        }
                    } else {
                        recognized = ("Unknown", 0.0)
                    }
                    
                    newRecognitionResults.append(RecognitionSnapshot(
                        name: recognized.name,
                        similarity: recognized.similarity,
                        boundingBox: face.boundingBox
                    ))
                }
                
                let smoothedResults = smoothedRecognitionResults(
                    current: newRecognitionResults,
                    previous: lastRawRecognitionResults
                )
                lastRawRecognitionResults = smoothedResults
                lastRecognitionResults = stabilizedRecognitionResults(current: smoothedResults)
            }
            
            for face in faces {
                if let matched = bestMatch(for: face.boundingBox, in: lastRecognitionResults) {
                    results.append((matched.name, matched.similarity, face.boundingBox))
                } else {
                    results.append(("Unknown", 0.0, face.boundingBox))
                }
            }
            
            if isMaskEnabled {
                for face in faces {
                    let recognizedName = results.first { $0.boundingBox == face.boundingBox }?.name
                    if currentMaskName == "photo",
                       let recognizedName,
                       recognizedName != "Unknown",
                       let customMaskImage = faceRecognizer.customMaskImage(for: recognizedName) {
                        image = maskRenderer.renderMask(
                            on: image,
                            customMaskImage: customMaskImage,
                            landmarks: face.landmarks,
                            boundingBox: face.boundingBox
                        )
                    } else {
                        let maskName = maskName(for: recognizedName)
                        image = maskRenderer.renderMask(
                            on: image,
                            maskName: maskName,
                            landmarks: face.landmarks,
                            boundingBox: face.boundingBox
                        )
                    }
                }
            }
        }
        
        DispatchQueue.main.async { [weak self] in
            self?.currentFrame = image
            self?.detectedFaces = faces
            if !(self?.isRegistering ?? false) {
                self?.recognitionResults = results
            }
        }
    }
    
    private func processRegistrationFrame(image: UIImage, faces: [FaceLandmarker.DetectedFace]) {
        registrationFrameCount += 1
        
        guard registrationFrameCount % registrationInterval == 0 else { return }
        
        guard let face = primaryFace(from: faces),
              let landmarks5 = FaceLandmarker.extractFivePoints(from: face.landmarks),
              let preparedFace = faceRecognizer.prepareFace(
                image: image,
                boundingBox: face.boundingBox,
                landmarks5: landmarks5
              ),
              let embedding = faceRecognizer.extractEmbedding(alignedFace: preparedFace.alignedFace),
              let structureDescriptor = faceRecognizer.extractStructureDescriptor(from: face.landmarks3D),
              let alignedFaceBase64 = encodeAlignedSampleImage(preparedFace.alignedFace) else {
            print("⚠️ No usable face detected in registration frame")
            return
        }
        
        let quality = faceRecognizer.qualityScore(
            alignedFace: preparedFace.alignedFace,
            landmarks5: preparedFace.localizedLandmarks5
        )
        guard quality >= enrollmentQualityThreshold else {
            print("⚠️ Skipped low-quality registration frame: \(quality)")
            return
        }
        
        registrationSamples.append(RegistrationSample(
            embedding: embedding,
            structureDescriptor: structureDescriptor,
            alignedFaceBase64: alignedFaceBase64,
            qualityScore: quality
        ))
        if quality >= bestRegistrationPreviewQuality,
           let previewBase64 = encodeAlignedSampleImage(preparedFace.alignedFace) {
            bestRegistrationPreviewQuality = quality
            bestRegistrationPreviewBase64 = previewBase64
        }
        
        DispatchQueue.main.async { [weak self] in
            self?.registrationProgress = self?.registrationSamples.count ?? 0
        }
        
        print("📸 Captured embedding \(registrationSamples.count)/\(registrationTotal) quality=\(String(format: "%.2f", quality))")
        
        if registrationSamples.count >= registrationTotal {
            completeRegistration()
        }
    }
    
    private func completeRegistration() {
        let curatedIndices = faceRecognizer.curateEnrollmentIndices(for: registrationSamples.map(\.embedding))
        let curatedSamples = curatedIndices.map { registrationSamples[$0] }
        let curatedEmbeddings = curatedSamples.map(\.embedding)
        let curatedRegistrationSamples = curatedSamples.map {
            RegistrationSampleRecord(
                alignedFaceBase64: $0.alignedFaceBase64,
                qualityScore: $0.qualityScore,
                structureDescriptor: $0.structureDescriptor
            )
        }
        faceRecognizer.replaceRegistration(
            name: registrationName,
            embeddings: curatedEmbeddings,
            previewImageBase64: bestRegistrationPreviewBase64,
            registrationSamples: curatedRegistrationSamples
        )
        
        print("✅ Registration complete: \(registrationName) with \(curatedEmbeddings.count) curated embeddings")
        
        DispatchQueue.main.async { [weak self] in
            self?.isRegistering = false
            self?.registrationProgress = 0
        }
        
        registrationName = ""
        registrationSamples = []
        bestRegistrationPreviewBase64 = nil
        bestRegistrationPreviewQuality = 0
    }
    
    private func primaryFace(from faces: [FaceLandmarker.DetectedFace]) -> FaceLandmarker.DetectedFace? {
        faces.max { lhs, rhs in
            lhs.boundingBox.width * lhs.boundingBox.height < rhs.boundingBox.width * rhs.boundingBox.height
        }
    }
    
    private func smoothedDetectedFaces(
        current: [FaceLandmarker.DetectedFace],
        previous: [FaceLandmarker.DetectedFace]
    ) -> [FaceLandmarker.DetectedFace] {
        current.map { face in
            guard let prior = bestFaceMatch(for: face.boundingBox, in: previous),
                  prior.landmarks.count == face.landmarks.count,
                  prior.landmarks3D.count == face.landmarks3D.count else {
                return face
            }
            
            let currentWeight: CGFloat = 0.62
            let previousWeight: CGFloat = 1.0 - currentWeight
            let blendedLandmarks = zip(prior.landmarks, face.landmarks).map { previousPoint, currentPoint in
                CGPoint(
                    x: previousPoint.x * previousWeight + currentPoint.x * currentWeight,
                    y: previousPoint.y * previousWeight + currentPoint.y * currentWeight
                )
            }
            let currentWeight3D: Float = 0.62
            let previousWeight3D: Float = 1.0 - currentWeight3D
            let blendedLandmarks3D = zip(prior.landmarks3D, face.landmarks3D).map { previousPoint, currentPoint in
                previousPoint * previousWeight3D + currentPoint * currentWeight3D
            }
            
            return FaceLandmarker.DetectedFace(
                landmarks: blendedLandmarks,
                landmarks3D: blendedLandmarks3D,
                boundingBox: boundingBox(for: blendedLandmarks)
            )
        }
    }
    
    private func bestFaceMatch(
        for boundingBox: CGRect,
        in faces: [FaceLandmarker.DetectedFace]
    ) -> FaceLandmarker.DetectedFace? {
        var bestFace: FaceLandmarker.DetectedFace?
        var bestScore: CGFloat = 0
        
        for face in faces {
            let score = matchScore(boundingBox, face.boundingBox)
            if score > bestScore {
                bestScore = score
                bestFace = face
            }
        }
        
        return bestScore >= 0.24 ? bestFace : nil
    }
    
    private func boundingBox(for landmarks: [CGPoint]) -> CGRect {
        guard let first = landmarks.first else {
            return .zero
        }
        
        var minX = first.x
        var minY = first.y
        var maxX = first.x
        var maxY = first.y
        
        for point in landmarks.dropFirst() {
            minX = min(minX, point.x)
            minY = min(minY, point.y)
            maxX = max(maxX, point.x)
            maxY = max(maxY, point.y)
        }
        
        return CGRect(
            x: minX,
            y: minY,
            width: maxX - minX,
            height: maxY - minY
        )
    }
    
    private func smoothedRecognitionResults(
        current: [RecognitionSnapshot],
        previous: [RecognitionSnapshot]
    ) -> [RecognitionSnapshot] {
        current.map { candidate in
            guard let prior = bestMatch(for: candidate.boundingBox, in: previous) else {
                return candidate
            }
            
            if candidate.name == prior.name {
                let blended = prior.similarity * 0.35 + candidate.similarity * 0.65
                return RecognitionSnapshot(
                    name: candidate.name,
                    similarity: blended,
                    boundingBox: candidate.boundingBox
                )
            }
            
            if candidate.name == "Unknown", prior.name != "Unknown", prior.similarity > 0.62 {
                return RecognitionSnapshot(
                    name: prior.name,
                    similarity: prior.similarity * 0.92,
                    boundingBox: candidate.boundingBox
                )
            }
            
            if candidate.name != "Unknown", prior.name != "Unknown", candidate.name != prior.name {
                if candidate.similarity >= prior.similarity + 0.08 {
                    return candidate
                }
                
                if prior.similarity >= candidate.similarity + 0.05 {
                    return RecognitionSnapshot(
                        name: prior.name,
                        similarity: prior.similarity * 0.90,
                        boundingBox: candidate.boundingBox
                    )
                }
                
                return RecognitionSnapshot(
                    name: "Unknown",
                    similarity: max(candidate.similarity, prior.similarity) * 0.88,
                    boundingBox: candidate.boundingBox
                )
            }
            
            return candidate
        }
    }
    
    private func stabilizedRecognitionResults(current: [RecognitionSnapshot]) -> [RecognitionSnapshot] {
        var updatedStates: [FaceIdentityState] = []
        var stabilized: [RecognitionSnapshot] = []
        var usedStateIndices: Set<Int> = []
        let orderedCurrent = current.sorted {
            ($0.boundingBox.width * $0.boundingBox.height) > ($1.boundingBox.width * $1.boundingBox.height)
        }
        
        for snapshot in orderedCurrent {
            let matchedStateIndex = bestIdentityStateIndex(
                for: snapshot.boundingBox,
                in: identityStates,
                excluding: usedStateIndices
            )
            if let matchedStateIndex {
                usedStateIndices.insert(matchedStateIndex)
            }
            
            var state = matchedStateIndex.map { identityStates[$0] } ?? FaceIdentityState(
                boundingBox: snapshot.boundingBox,
                candidateName: nil,
                candidateSimilarity: 0,
                candidateStreak: 0,
                confirmedName: nil,
                confirmedSimilarity: 0,
                unknownStreak: 0,
                lockStreak: 0,
                isLocked: false,
                velocity: .zero,
                missingStreak: 0
            )
            
            state.velocity = blendedVelocity(
                previous: state.velocity,
                from: state.boundingBox,
                to: snapshot.boundingBox
            )
            state.boundingBox = snapshot.boundingBox
            state.missingStreak = 0
            
            if snapshot.name == "Unknown" {
                if state.isLocked, let confirmedName = state.confirmedName {
                    state.unknownStreak += 1
                    if state.unknownStreak > unknownRetentionLimit {
                        state.confirmedName = nil
                        state.confirmedSimilarity = 0
                        state.isLocked = false
                        state.lockStreak = 0
                        stabilized.append(snapshot)
                        updatedStates.append(state)
                        continue
                    }
                    state.confirmedSimilarity *= 0.97
                    stabilized.append(RecognitionSnapshot(
                        name: confirmedName,
                        similarity: state.confirmedSimilarity,
                        boundingBox: snapshot.boundingBox
                    ))
                    updatedStates.append(state)
                    continue
                }
                
                state.unknownStreak += 1
                state.candidateName = nil
                state.candidateSimilarity = 0
                state.candidateStreak = 0
                state.lockStreak = max(state.lockStreak - 1, 0)
                
                if state.unknownStreak >= unknownRetentionLimit {
                    state.confirmedName = nil
                    state.confirmedSimilarity = 0
                    state.isLocked = false
                    state.lockStreak = 0
                    stabilized.append(snapshot)
                } else if let confirmedName = state.confirmedName, state.confirmedSimilarity > 0.55 {
                    state.confirmedSimilarity *= 0.91
                    stabilized.append(RecognitionSnapshot(
                        name: confirmedName,
                        similarity: state.confirmedSimilarity,
                        boundingBox: snapshot.boundingBox
                    ))
                } else {
                    stabilized.append(snapshot)
                }
                
                updatedStates.append(state)
                continue
            }
            
            state.unknownStreak = 0
            
            if snapshot.name == state.confirmedName {
                state.candidateName = snapshot.name
                state.candidateSimilarity = snapshot.similarity
                state.candidateStreak = 0
                state.confirmedSimilarity = state.confirmedSimilarity * 0.35 + snapshot.similarity * 0.65
                if snapshot.similarity >= 0.68 {
                    state.lockStreak += 1
                    if state.lockStreak >= 2 {
                        state.isLocked = true
                    }
                } else {
                    state.lockStreak = max(state.lockStreak - 1, 0)
                }
                stabilized.append(RecognitionSnapshot(
                    name: snapshot.name,
                    similarity: state.confirmedSimilarity,
                    boundingBox: snapshot.boundingBox
                ))
                updatedStates.append(state)
                continue
            }
            
            if snapshot.name == state.candidateName {
                state.candidateStreak += 1
                state.candidateSimilarity = max(snapshot.similarity, state.candidateSimilarity * 0.4 + snapshot.similarity * 0.6)
            } else {
                state.candidateName = snapshot.name
                state.candidateSimilarity = snapshot.similarity
                state.candidateStreak = 1
            }
            
            if state.isLocked, let confirmedName = state.confirmedName {
                let canBreakLock =
                    state.candidateName != confirmedName &&
                    state.candidateStreak >= 3 &&
                    state.candidateSimilarity >= state.confirmedSimilarity + 0.16
                
                if !canBreakLock {
                    state.confirmedSimilarity *= 0.985
                    stabilized.append(RecognitionSnapshot(
                        name: confirmedName,
                        similarity: state.confirmedSimilarity,
                        boundingBox: snapshot.boundingBox
                    ))
                    updatedStates.append(state)
                    continue
                }
                
                state.isLocked = false
                state.lockStreak = 0
            }
            
            if let confirmedName = state.confirmedName {
                if state.candidateName == confirmedName {
                    stabilized.append(RecognitionSnapshot(
                        name: confirmedName,
                        similarity: state.confirmedSimilarity,
                        boundingBox: snapshot.boundingBox
                    ))
                } else if state.candidateStreak >= 2 && state.candidateSimilarity >= state.confirmedSimilarity + 0.08 {
                    state.confirmedName = snapshot.name
                    state.confirmedSimilarity = state.candidateSimilarity
                    stabilized.append(RecognitionSnapshot(
                        name: snapshot.name,
                        similarity: state.confirmedSimilarity,
                        boundingBox: snapshot.boundingBox
                    ))
                } else {
                    state.confirmedSimilarity *= 0.97
                    stabilized.append(RecognitionSnapshot(
                        name: confirmedName,
                        similarity: state.confirmedSimilarity,
                        boundingBox: snapshot.boundingBox
                    ))
                }
            } else if state.candidateStreak >= 2 || snapshot.similarity >= 0.74 {
                state.confirmedName = snapshot.name
                state.confirmedSimilarity = state.candidateSimilarity
                stabilized.append(RecognitionSnapshot(
                    name: snapshot.name,
                    similarity: state.confirmedSimilarity,
                    boundingBox: snapshot.boundingBox
                ))
            } else {
                stabilized.append(RecognitionSnapshot(
                    name: "Unknown",
                    similarity: 0,
                    boundingBox: snapshot.boundingBox
                ))
            }
            
            updatedStates.append(state)
        }
        
        for (index, priorState) in identityStates.enumerated() where !usedStateIndices.contains(index) {
            var state = priorState
            guard let confirmedName = state.confirmedName else { continue }
            
            state.missingStreak += 1
            guard state.missingStreak <= trackingRetentionLimit else { continue }
            
            state.boundingBox = predictedBoundingBox(for: state)
            state.unknownStreak = min(state.unknownStreak + 1, unknownRetentionLimit)
            state.candidateName = nil
            state.candidateSimilarity = 0
            state.candidateStreak = 0
            state.lockStreak = max(state.lockStreak - 1, 0)
            state.confirmedSimilarity *= state.isLocked ? 0.97 : 0.93
            
            if !state.isLocked && state.unknownStreak >= unknownRetentionLimit {
                continue
            }
            
            if state.confirmedSimilarity <= 0.45 && !state.isLocked {
                continue
            }
            
            stabilized.append(RecognitionSnapshot(
                name: confirmedName,
                similarity: state.confirmedSimilarity,
                boundingBox: state.boundingBox
            ))
            updatedStates.append(state)
        }
        
        identityStates = updatedStates
        return stabilized
    }
    
    private func hasNearbyFace(around boundingBox: CGRect, in snapshots: [RecognitionSnapshot]) -> Bool {
        for snapshot in snapshots where snapshot.boundingBox != boundingBox {
            let overlap = intersectionOverUnion(boundingBox, snapshot.boundingBox)
            let distanceScore = centerDistanceScore(boundingBox, snapshot.boundingBox)
            if overlap > 0.08 || distanceScore > 0.25 {
                return true
            }
        }
        return false
    }
    
    private func maskName(for recognizedName: String?) -> String {
        if currentMaskName == "blur" {
            return "blur"
        }
        
        guard let recognizedName, recognizedName != "Unknown" else {
            return "blur"
        }
        
        if currentMaskName == "photo" {
            if let assignedMask = faceRecognizer.assignedMaskName(for: recognizedName),
               assignedMask != "none" {
                return assignedMask
            }
            
            return "blur"
        }
        
        if let assignedMask = faceRecognizer.assignedMaskName(for: recognizedName),
           assignedMask != "none" {
            return assignedMask
        }
        
        if currentMaskName != "none" {
            return currentMaskName
        }
        
        return "blur"
    }
    
    private func encodeAlignedSampleImage(_ image: UIImage) -> String? {
        if let data = image.pngData() {
            return data.base64EncodedString()
        }
        
        guard let data = image.jpegData(compressionQuality: 0.95) else {
            return nil
        }
        return data.base64EncodedString()
    }
    
    private func bestIdentityStateIndex(
        for boundingBox: CGRect,
        in states: [FaceIdentityState],
        excluding excludedIndices: Set<Int>
    ) -> Int? {
        var bestIndex: Int?
        var bestScore: CGFloat = 0
        
        for (index, state) in states.enumerated() where !excludedIndices.contains(index) {
            let score = trackingScore(boundingBox, state)
            if score > bestScore {
                bestScore = score
                bestIndex = index
            }
        }
        
        return bestScore >= 0.16 ? bestIndex : nil
    }
    
    private func trackingScore(_ boundingBox: CGRect, _ state: FaceIdentityState) -> CGFloat {
        let predictedBox = predictedBoundingBox(for: state)
        let predictedScore = matchScore(boundingBox, predictedBox)
        let currentScore = matchScore(boundingBox, state.boundingBox)
        let sizeScore = sizeSimilarityScore(boundingBox, predictedBox)
        let lockBonus: CGFloat = state.isLocked ? 0.04 : 0
        
        return max(predictedScore, currentScore * 0.92) * 0.78 + sizeScore * 0.22 + lockBonus
    }
    
    private func predictedBoundingBox(for state: FaceIdentityState) -> CGRect {
        guard state.boundingBox.width > 0, state.boundingBox.height > 0 else {
            return state.boundingBox
        }
        
        let steps = CGFloat(max(1, state.missingStreak + 1))
        let dx = state.velocity.dx * steps
        let dy = state.velocity.dy * steps
        var predictedBox = state.boundingBox.offsetBy(dx: dx, dy: dy)
        let motionMagnitude = max(abs(dx), abs(dy))
        let expansion = motionMagnitude * 0.35 + max(state.boundingBox.width, state.boundingBox.height) * CGFloat(state.missingStreak) * 0.05
        
        if expansion > 0 {
            predictedBox = predictedBox.insetBy(dx: -expansion, dy: -expansion)
        }
        
        return predictedBox
    }
    
    private func blendedVelocity(previous: CGVector, from oldBox: CGRect, to newBox: CGRect) -> CGVector {
        guard oldBox.width > 0, oldBox.height > 0, newBox.width > 0, newBox.height > 0 else {
            return previous
        }
        
        let measuredVelocity = CGVector(
            dx: newBox.midX - oldBox.midX,
            dy: newBox.midY - oldBox.midY
        )
        
        return CGVector(
            dx: previous.dx * 0.45 + measuredVelocity.dx * 0.55,
            dy: previous.dy * 0.45 + measuredVelocity.dy * 0.55
        )
    }
    
    private func sizeSimilarityScore(_ lhs: CGRect, _ rhs: CGRect) -> CGFloat {
        guard lhs.width > 0, lhs.height > 0, rhs.width > 0, rhs.height > 0 else {
            return 0
        }
        
        let widthScore = min(lhs.width, rhs.width) / max(lhs.width, rhs.width)
        let heightScore = min(lhs.height, rhs.height) / max(lhs.height, rhs.height)
        return widthScore * 0.5 + heightScore * 0.5
    }
    
    private func bestMatch(for boundingBox: CGRect, in snapshots: [RecognitionSnapshot]) -> RecognitionSnapshot? {
        var bestSnapshot: RecognitionSnapshot?
        var bestScore: CGFloat = 0
        
        for snapshot in snapshots {
            let score = matchScore(boundingBox, snapshot.boundingBox)
            if score > bestScore {
                bestScore = score
                bestSnapshot = snapshot
            }
        }
        
        return bestScore >= 0.14 ? bestSnapshot : nil
    }
    
    private func matchScore(_ lhs: CGRect, _ rhs: CGRect) -> CGFloat {
        let overlap = intersectionOverUnion(lhs, rhs)
        let distanceScore = centerDistanceScore(lhs, rhs)
        return overlap * 0.7 + distanceScore * 0.3
    }
    
    private func centerDistanceScore(_ lhs: CGRect, _ rhs: CGRect) -> CGFloat {
        let lhsCenter = CGPoint(x: lhs.midX, y: lhs.midY)
        let rhsCenter = CGPoint(x: rhs.midX, y: rhs.midY)
        let distance = hypot(lhsCenter.x - rhsCenter.x, lhsCenter.y - rhsCenter.y)
        let maxLhs = max(lhs.width, lhs.height)
        let maxRhs = max(rhs.width, rhs.height)
        let scale = max(max(maxLhs, maxRhs), 1)
        return max(0, 1 - distance / (scale * 1.2))
    }
    
    private func intersectionOverUnion(_ lhs: CGRect, _ rhs: CGRect) -> CGFloat {
        let intersection = lhs.intersection(rhs)
        guard !intersection.isNull else { return 0 }
        
        let intersectionArea = intersection.width * intersection.height
        let unionArea = lhs.width * lhs.height + rhs.width * rhs.height - intersectionArea
        guard unionArea > 0 else { return 0 }
        return intersectionArea / unionArea
    }
    
    private func imageFromSampleBuffer(_ sampleBuffer: CMSampleBuffer) -> UIImage? {
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return nil }
        
        let ciImage = CIImage(cvPixelBuffer: pixelBuffer)
        let context = CIContext()
        
        guard let cgImage = context.createCGImage(ciImage, from: ciImage.extent) else { return nil }
        
        return UIImage(cgImage: cgImage)
    }
    
    private func timestampInMilliseconds(for sampleBuffer: CMSampleBuffer) -> Int {
        let timestamp = CMSampleBufferGetPresentationTimeStamp(sampleBuffer)
        guard timestamp.isValid else {
            return Int((ProcessInfo.processInfo.systemUptime * 1000).rounded())
        }
        
        return Int((CMTimeGetSeconds(timestamp) * 1000).rounded())
    }
}
