import MediaPipeTasksVision
import UIKit
import simd

class FaceLandmarker {
    private var landmarker: MediaPipeTasksVision.FaceLandmarker?
    
    // 顔の各部位のインデックス
    static let faceOvalIndices = [
        10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
        397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
        172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109
    ]
    
    static let leftEyeIndices = [
        33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246
    ]
    
    static let rightEyeIndices = [
        362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398
    ]
    
    static let lipsOuterIndices = [
        61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185
    ]
    
    static let lipsInnerIndices = [
        78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191
    ]
    
    static let leftEyebrowIndices = [
        276, 283, 282, 295, 285, 300, 293, 334, 296, 336
    ]
    
    static let rightEyebrowIndices = [
        46, 53, 52, 65, 55, 70, 63, 105, 66, 107
    ]
    
    static let noseIndices = [
        168, 6, 197, 195, 5, 4, 1, 19, 94, 2
    ]
    
    init() {
        setupLandmarker()
    }
    
    private func setupLandmarker() {
        guard let modelPath = Bundle.main.path(forResource: "face_landmarker", ofType: "task") else {
            print("❌ Error: face_landmarker.task not found in bundle")
            return
        }
        print("✅ Found MediaPipe model at: \(modelPath)")
        
        do {
            let options = FaceLandmarkerOptions()
            options.baseOptions.modelAssetPath = modelPath
            options.runningMode = .video
            options.numFaces = 5
            options.minFaceDetectionConfidence = 0.5
            options.minFacePresenceConfidence = 0.5
            options.minTrackingConfidence = 0.5
            
            landmarker = try MediaPipeTasksVision.FaceLandmarker(options: options)
            print("✅ FaceLandmarker initialized successfully")
        } catch {
            print("❌ Error creating FaceLandmarker: \(error)")
        }
    }
    
    struct DetectedFace {
        let landmarks: [CGPoint]
        let landmarks3D: [SIMD3<Float>]
        let boundingBox: CGRect
    }
    
    func detect(image: UIImage, timestampInMilliseconds: Int) -> [DetectedFace] {
        guard let landmarker = landmarker else {
            print("❌ Landmarker not initialized")
            return []
        }
        
        guard let _ = image.cgImage else {
            print("❌ Failed to get CGImage")
            return []
        }
        
        do {
            let mpImage = try MPImage(uiImage: image)
            let result = try landmarker.detect(
                videoFrame: mpImage,
                timestampInMilliseconds: timestampInMilliseconds
            )
            return processResult(result, imageSize: image.size)
        } catch {
            print("❌ Detection error: \(error)")
            return []
        }
    }
    
    private func processResult(_ result: FaceLandmarkerResult, imageSize: CGSize) -> [DetectedFace] {
        var faces: [DetectedFace] = []
        
        for faceLandmarks in result.faceLandmarks {
            var points: [CGPoint] = []
            var points3D: [SIMD3<Float>] = []
            var minX: CGFloat = 1.0, minY: CGFloat = 1.0
            var maxX: CGFloat = 0.0, maxY: CGFloat = 0.0
            
            for landmark in faceLandmarks {
                let x = CGFloat(landmark.x)
                let y = CGFloat(landmark.y)
                points.append(CGPoint(x: x * imageSize.width, y: y * imageSize.height))
                points3D.append(SIMD3<Float>(landmark.x, landmark.y, landmark.z))
                
                minX = min(minX, x)
                minY = min(minY, y)
                maxX = max(maxX, x)
                maxY = max(maxY, y)
            }
            
            let boundingBox = CGRect(
                x: minX * imageSize.width,
                y: minY * imageSize.height,
                width: (maxX - minX) * imageSize.width,
                height: (maxY - minY) * imageSize.height
            )
            
            faces.append(DetectedFace(landmarks: points, landmarks3D: points3D, boundingBox: boundingBox))
        }
        
        return faces
    }
    
    static func extractFivePoints(from landmarks: [CGPoint]) -> [CGPoint]? {
        guard landmarks.count >= 468 else {
            print("❌ Expected at least 468 landmarks, got \(landmarks.count)")
            return nil
        }
        
        let leftEye = CGPoint(
            x: (landmarks[33].x + landmarks[133].x) / 2,
            y: (landmarks[33].y + landmarks[133].y) / 2
        )
        let rightEye = CGPoint(
            x: (landmarks[362].x + landmarks[263].x) / 2,
            y: (landmarks[362].y + landmarks[263].y) / 2
        )
        let nose = landmarks[1]
        let leftMouth = landmarks[61]
        let rightMouth = landmarks[291]
        
        return [leftEye, rightEye, nose, leftMouth, rightMouth]
    }
}
