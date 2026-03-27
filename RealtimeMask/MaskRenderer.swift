import UIKit
import CoreGraphics

class MaskRenderer {
    static let availableMaskNames = ["none", "blur", "color", "cat", "dog"]
    
    static func displayName(for maskName: String) -> String {
        switch maskName {
        case "photo":
            return "写真"
        case "none":
            return "なし"
        case "blur":
            return "モザイク"
        case "color":
            return "カラー"
        case "cat":
            return "猫"
        case "dog":
            return "犬"
        default:
            return maskName
        }
    }
    
    // マスク画像（Bundleから読み込み）
    private var maskImages: [String: UIImage] = [:]
    private var currentMaskName: String = "default"
    
    init() {
        loadMaskImages()
    }
    
    private func loadMaskImages() {
        // デフォルトマスク（あとで画像を追加可能）
        // 今は色付き半透明マスクを生成
        maskImages["none"] = nil
        maskImages["blur"] = nil  // ぼかしマスク（特殊処理）
        maskImages["color"] = createColorMask(color: .blue.withAlphaComponent(0.5))
        maskImages["cat"] = loadBundleImage(named: "mask_cat")
        maskImages["dog"] = loadBundleImage(named: "mask_dog")
    }
    
    private func loadBundleImage(named: String) -> UIImage? {
        return UIImage(named: named)
    }
    
    private func createColorMask(color: UIColor) -> UIImage {
        let size = CGSize(width: 200, height: 200)
        UIGraphicsBeginImageContextWithOptions(size, false, 1.0)
        color.setFill()
        UIBezierPath(ovalIn: CGRect(origin: .zero, size: size)).fill()
        let image = UIGraphicsGetImageFromCurrentImageContext()!
        UIGraphicsEndImageContext()
        return image
    }
    
    func setMask(name: String) {
        currentMaskName = name
    }
    
    func getCurrentMaskName() -> String {
        return currentMaskName
    }
    
    func getAvailableMasks() -> [String] {
        MaskRenderer.availableMaskNames
    }
    
    // 顔にマスクを合成
    func renderMask(on image: UIImage, landmarks: [CGPoint], boundingBox: CGRect) -> UIImage {
        renderMask(on: image, maskName: currentMaskName, landmarks: landmarks, boundingBox: boundingBox)
    }
    
    func renderMask(on image: UIImage, customMaskImage: UIImage, landmarks: [CGPoint], boundingBox: CGRect) -> UIImage {
        UIGraphicsBeginImageContextWithOptions(image.size, false, image.scale)
        image.draw(at: .zero)
        
        guard let context = UIGraphicsGetCurrentContext() else {
            UIGraphicsEndImageContext()
            return image
        }
        
        renderCircularPhotoMask(
            context: context,
            maskImage: customMaskImage,
            landmarks: landmarks,
            boundingBox: boundingBox
        )
        
        let result = UIGraphicsGetImageFromCurrentImageContext() ?? image
        UIGraphicsEndImageContext()
        
        return result
    }
    
    func renderMask(on image: UIImage, maskName: String, landmarks: [CGPoint], boundingBox: CGRect) -> UIImage {
        guard maskName != "none" else { return image }
        
        UIGraphicsBeginImageContextWithOptions(image.size, false, image.scale)
        image.draw(at: .zero)
        
        guard let context = UIGraphicsGetCurrentContext() else {
            UIGraphicsEndImageContext()
            return image
        }
        
        if maskName == "blur" {
            renderBlurMask(
                context: context,
                landmarks: landmarks,
                boundingBox: boundingBox,
                imageSize: image.size
            )
        } else if maskName == "color" {
            renderColorMask(context: context, landmarks: landmarks, imageSize: image.size)
        } else if let maskImage = maskImages[maskName] {
            renderImageMask(context: context, maskImage: maskImage, landmarks: landmarks, boundingBox: boundingBox, imageSize: image.size)
        }
        
        let result = UIGraphicsGetImageFromCurrentImageContext() ?? image
        UIGraphicsEndImageContext()
        
        return result
    }
    
    // 顔の輪郭に沿った多角形マスク（色塗り）
    private func renderColorMask(context: CGContext, landmarks: [CGPoint], imageSize: CGSize) {
        let faceOvalIndices = [
            10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
            397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
            172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109
        ]
        
        guard landmarks.count >= 468 else { return }
        
        let path = UIBezierPath()
        var first = true
        
        for index in faceOvalIndices {
            let point = landmarks[index]
            if first {
                path.move(to: point)
                first = false
            } else {
                path.addLine(to: point)
            }
        }
        path.close()
        
        context.saveGState()
        context.setFillColor(UIColor.blue.withAlphaComponent(0.4).cgColor)
        context.addPath(path.cgPath)
        context.fillPath()
        context.restoreGState()
    }
    
    // ぼかしマスク
    private func renderBlurMask(
        context: CGContext,
        landmarks: [CGPoint],
        boundingBox: CGRect,
        imageSize: CGSize
    ) {
        let path = faceCoveragePath(landmarks: landmarks, boundingBox: boundingBox)
        guard !path.isEmpty else { return }
        
        // 検出できているランドマーク全体を覆う path を使う
        context.saveGState()
        context.addPath(path.cgPath)
        context.clip()
        
        // ピクセル化されたぼかし効果
        let bounds = path.bounds
        let pixelSize: CGFloat = 15
        let minX = max(0, bounds.minX)
        let minY = max(0, bounds.minY)
        let maxX = min(imageSize.width, bounds.maxX)
        let maxY = min(imageSize.height, bounds.maxY)
        
        for y in stride(from: minY, to: maxY, by: pixelSize) {
            for x in stride(from: minX, to: maxX, by: pixelSize) {
                let rect = CGRect(x: x, y: y, width: pixelSize, height: pixelSize)
                // ランダムなグレー色でモザイク
                let gray = CGFloat.random(in: 0.3...0.7)
                context.setFillColor(UIColor(white: gray, alpha: 0.8).cgColor)
                context.fill(rect)
            }
        }
        
        context.restoreGState()
    }
    
    // 画像マスク
    private func renderImageMask(context: CGContext, maskImage: UIImage, landmarks: [CGPoint], boundingBox: CGRect, imageSize: CGSize) {
        guard landmarks.count >= 468 else { return }
        
        // 顔の角度を計算
        let leftEye = CGPoint(
            x: (landmarks[33].x + landmarks[133].x) / 2,
            y: (landmarks[33].y + landmarks[133].y) / 2
        )
        let rightEye = CGPoint(
            x: (landmarks[362].x + landmarks[263].x) / 2,
            y: (landmarks[362].y + landmarks[263].y) / 2
        )
        
        let angle = atan2(rightEye.y - leftEye.y, rightEye.x - leftEye.x)
        
        // 顔のサイズに合わせてスケール
        let eyeDistance = hypot(rightEye.x - leftEye.x, rightEye.y - leftEye.y)
        let scale = eyeDistance / 60  // マスク画像の目の間隔を基準
        
        let faceCenterX = (leftEye.x + rightEye.x) / 2
        let faceCenterY = (leftEye.y + rightEye.y) / 2 + eyeDistance * 0.3  // 少し下にずらす
        
        context.saveGState()
        context.translateBy(x: faceCenterX, y: faceCenterY)
        context.rotate(by: angle)
        context.scaleBy(x: scale, y: scale)
        
        let maskSize = maskImage.size
        let drawRect = CGRect(
            x: -maskSize.width / 2,
            y: -maskSize.height / 2,
            width: maskSize.width,
            height: maskSize.height
        )
        
        maskImage.draw(in: drawRect)
        context.restoreGState()
    }
    
    private func renderCircularPhotoMask(
        context: CGContext,
        maskImage: UIImage,
        landmarks: [CGPoint],
        boundingBox: CGRect
    ) {
        let circleRect = faceCircleRect(landmarks: landmarks, boundingBox: boundingBox)
        guard circleRect.width > 1, circleRect.height > 1 else { return }
        
        context.saveGState()
        let clipPath = UIBezierPath(ovalIn: circleRect)
        context.addPath(clipPath.cgPath)
        context.clip()
        drawAspectFill(maskImage, in: circleRect)
        context.restoreGState()
        
        context.saveGState()
        context.setStrokeColor(UIColor.white.withAlphaComponent(0.22).cgColor)
        context.setLineWidth(max(2, circleRect.width * 0.018))
        context.strokeEllipse(in: circleRect)
        context.restoreGState()
    }
    
    private func faceCoveragePath(landmarks: [CGPoint], boundingBox: CGRect) -> UIBezierPath {
        let detectedPoints = detectedLandmarkPoints(landmarks: landmarks, boundingBox: boundingBox)
        guard detectedPoints.count >= 3 else { return UIBezierPath(rect: boundingBox) }
        
        // 468点のうち検出できている点が path の外に出ないよう、全点の凸包を使う
        let hullPoints = convexHull(of: detectedPoints)
        return closedPath(from: hullPoints)
    }
    
    private func detectedLandmarkPoints(landmarks: [CGPoint], boundingBox: CGRect) -> [CGPoint] {
        if landmarks.count >= 3 {
            return landmarks
        }
        
        return [
            CGPoint(x: boundingBox.minX, y: boundingBox.minY),
            CGPoint(x: boundingBox.maxX, y: boundingBox.minY),
            CGPoint(x: boundingBox.maxX, y: boundingBox.maxY),
            CGPoint(x: boundingBox.minX, y: boundingBox.maxY)
        ]
    }
    
    private func closedPath(from points: [CGPoint]) -> UIBezierPath {
        let path = UIBezierPath()
        guard let first = points.first else { return path }
        
        path.move(to: first)
        for point in points.dropFirst() {
            path.addLine(to: point)
        }
        path.close()
        return path
    }
    
    private func convexHull(of points: [CGPoint]) -> [CGPoint] {
        let sortedPoints = points
            .sorted {
                if $0.x == $1.x {
                    return $0.y < $1.y
                }
                return $0.x < $1.x
            }
            .reduce(into: [CGPoint]()) { result, point in
                if result.last != point {
                    result.append(point)
                }
            }
        
        guard sortedPoints.count > 2 else { return sortedPoints }
        
        func cross(_ origin: CGPoint, _ a: CGPoint, _ b: CGPoint) -> CGFloat {
            (a.x - origin.x) * (b.y - origin.y) - (a.y - origin.y) * (b.x - origin.x)
        }
        
        var lower: [CGPoint] = []
        for point in sortedPoints {
            while lower.count >= 2,
                  cross(lower[lower.count - 2], lower[lower.count - 1], point) <= 0 {
                lower.removeLast()
            }
            lower.append(point)
        }
        
        var upper: [CGPoint] = []
        for point in sortedPoints.reversed() {
            while upper.count >= 2,
                  cross(upper[upper.count - 2], upper[upper.count - 1], point) <= 0 {
                upper.removeLast()
            }
            upper.append(point)
        }
        
        lower.removeLast()
        upper.removeLast()
        return lower + upper
    }
    
    private func faceCircleRect(landmarks: [CGPoint], boundingBox: CGRect) -> CGRect {
        let ovalPoints = FaceLandmarker.faceOvalIndices.compactMap { index -> CGPoint? in
            guard index < landmarks.count else { return nil }
            return landmarks[index]
        }
        
        let sourceBounds: CGRect
        if let first = ovalPoints.first {
            var minX = first.x
            var minY = first.y
            var maxX = first.x
            var maxY = first.y
            
            for point in ovalPoints.dropFirst() {
                minX = min(minX, point.x)
                minY = min(minY, point.y)
                maxX = max(maxX, point.x)
                maxY = max(maxY, point.y)
            }
            
            sourceBounds = CGRect(
                x: minX,
                y: minY,
                width: maxX - minX,
                height: maxY - minY
            )
        } else {
            sourceBounds = boundingBox
        }
        
        let diameter = max(sourceBounds.width, sourceBounds.height) * 1.18
        let center = CGPoint(
            x: sourceBounds.midX,
            y: sourceBounds.midY - sourceBounds.height * 0.02
        )
        
        return CGRect(
            x: center.x - diameter / 2,
            y: center.y - diameter / 2,
            width: diameter,
            height: diameter
        )
    }
    
    private func drawAspectFill(_ image: UIImage, in rect: CGRect) {
        let imageSize = image.size
        guard imageSize.width > 0, imageSize.height > 0 else { return }
        
        let scale = max(rect.width / imageSize.width, rect.height / imageSize.height)
        let drawSize = CGSize(width: imageSize.width * scale, height: imageSize.height * scale)
        let drawRect = CGRect(
            x: rect.midX - drawSize.width / 2,
            y: rect.midY - drawSize.height / 2,
            width: drawSize.width,
            height: drawSize.height
        )
        
        image.draw(in: drawRect)
    }
}
