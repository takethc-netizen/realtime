import SwiftUI

struct ContentView: View {
    @StateObject private var faceRecognizer = FaceRecognizer()
    @StateObject private var cameraManager: CameraManager
    
    @State private var showingRegistration = false
    @State private var showingPersonList = false
    @State private var showingSettings = false
    @State private var registrationName = ""
    @State private var statusMessage = "起動中..."
    
    init() {
        let recognizer = FaceRecognizer()
        _faceRecognizer = StateObject(wrappedValue: recognizer)
        _cameraManager = StateObject(wrappedValue: CameraManager(faceRecognizer: recognizer))
    }
    
    var body: some View {
        ZStack {
            if let frame = cameraManager.currentFrame {
                CameraPreviewView(
                    image: frame,
                    faces: cameraManager.detectedFaces,
                    results: cameraManager.recognitionResults,
                    displayMode: cameraManager.displayMode
                )
                .ignoresSafeArea()
            } else {
                Color.black
                    .ignoresSafeArea()
                Text(statusMessage)
                    .foregroundColor(.white)
                    .font(.headline)
            }
            
            VStack {
                // 上部バー
                HStack {
                    // マスクトグル
                    Button(action: {
                        cameraManager.isMaskEnabled.toggle()
                    }) {
                        Image(systemName: cameraManager.isMaskEnabled ? "theatermasks.fill" : "theatermasks")
                            .font(.title2)
                            .foregroundColor(cameraManager.isMaskEnabled ? .green : .white)
                            .padding()
                            .background(Color.black.opacity(0.5))
                            .clipShape(Circle())
                    }
                    
                    // 表示モード切り替え
                    Menu {
                        ForEach(DisplayMode.allCases, id: \.self) { mode in
                            Button(action: {
                                cameraManager.displayMode = mode
                            }) {
                                HStack {
                                    Text(mode.rawValue)
                                    if cameraManager.displayMode == mode {
                                        Image(systemName: "checkmark")
                                    }
                                }
                            }
                        }
                    } label: {
                        Image(systemName: "face.smiling")
                            .font(.title2)
                            .foregroundColor(.white)
                            .padding()
                            .background(Color.black.opacity(0.5))
                            .clipShape(Circle())
                    }
                    
                    Menu {
                        ForEach(RecognitionMode.allCases, id: \.self) { mode in
                            Button(action: {
                                cameraManager.recognitionMode = mode
                            }) {
                                HStack {
                                    Text(mode.rawValue)
                                    if cameraManager.recognitionMode == mode {
                                        Image(systemName: "checkmark")
                                    }
                                }
                            }
                        }
                    } label: {
                        HStack(spacing: 6) {
                            Image(systemName: "brain.head.profile")
                                .font(.title3)
                            Text(cameraManager.recognitionMode.shortLabel)
                                .font(.subheadline.weight(.semibold))
                        }
                        .foregroundColor(.white)
                        .padding(.horizontal, 14)
                        .padding(.vertical, 12)
                        .background(Color.black.opacity(0.5))
                        .clipShape(Capsule())
                    }
                    
                    Spacer()
                    
                    // 設定ボタン
                    Button(action: {
                        showingSettings = true
                    }) {
                        Image(systemName: "gear")
                            .font(.title2)
                            .foregroundColor(.white)
                            .padding()
                            .background(Color.black.opacity(0.5))
                            .clipShape(Circle())
                    }
                }
                .padding()
                
                // 登録中の進捗表示
                if cameraManager.isRegistering {
                    VStack {
                        Text("正面を向いて少し動かしてください")
                            .font(.headline)
                            .foregroundColor(.white)
                        
                        Text("上下左右に少しだけ動かし、ブレや極端な横顔は避けてください")
                            .font(.subheadline)
                            .foregroundColor(.white.opacity(0.8))
                        
                        ProgressView(value: Double(cameraManager.registrationProgress),
                                   total: Double(cameraManager.registrationTotal))
                            .progressViewStyle(LinearProgressViewStyle(tint: .green))
                            .frame(width: 200)
                        
                        Text("\(cameraManager.registrationProgress) / \(cameraManager.registrationTotal)")
                            .font(.caption)
                            .foregroundColor(.white)
                        
                        Button("キャンセル") {
                            cameraManager.cancelRegistration()
                        }
                        .foregroundColor(.red)
                        .padding(.top, 8)
                    }
                    .padding()
                    .background(Color.black.opacity(0.7))
                    .cornerRadius(15)
                }
                
                Spacer()
                
                // 下部バー
                HStack {
                    // 新規登録ボタン
                    Button(action: {
                        showingRegistration = true
                    }) {
                        VStack {
                            Image(systemName: "person.badge.plus")
                                .font(.title)
                            Text("登録")
                                .font(.caption)
                        }
                        .foregroundColor(.white)
                        .padding()
                        .background(cameraManager.isRegistering ? Color.gray : Color.blue)
                        .cornerRadius(15)
                    }
                    .disabled(cameraManager.isRegistering)
                    
                    Spacer()
                    
                    if cameraManager.isMaskEnabled {
                        Picker("", selection: $cameraManager.currentMaskName) {
                            Text("写真").tag("photo")
                            Text("モザイク").tag("blur")
                        }
                        .pickerStyle(.segmented)
                        .frame(width: 190)
                        .onChange(of: cameraManager.currentMaskName) { _, newValue in
                            cameraManager.setMask(name: newValue)
                        }
                    }
                    
                    Spacer()
                    
                    // 登録者リストボタン
                    Button(action: {
                        showingPersonList = true
                    }) {
                        let count = faceRecognizer.database.count
                        let enabledCount = faceRecognizer.database.values.filter { $0.isEnabled }.count
                        
                        VStack {
                            Image(systemName: "person.3")
                                .font(.title)
                            Text("\(enabledCount)/\(count)")
                                .font(.caption)
                        }
                        .foregroundColor(.white)
                        .padding()
                        .background(Color.black.opacity(0.5))
                        .cornerRadius(15)
                    }
                }
                .padding()
            }
        }
        .onAppear {
            statusMessage = "カメラを起動中..."
            cameraManager.start()
        }
        .onDisappear {
            cameraManager.stop()
        }
        .alert("顔を登録", isPresented: $showingRegistration) {
            TextField("名前", text: $registrationName)
            Button("開始") {
                startRegistration()
            }
            Button("キャンセル", role: .cancel) {
                registrationName = ""
            }
        } message: {
            Text("名前を入力後、正面を向いたまま10秒ほど少し動いてください\n（上下左右に少し、暗所やブレは避ける）")
        }
        .sheet(isPresented: $showingPersonList) {
            PersonListView(faceRecognizer: faceRecognizer, cameraManager: cameraManager)
        }
        .sheet(isPresented: $showingSettings) {
            SettingsView(cameraManager: cameraManager)
        }
    }
    
    private func startRegistration() {
        guard !registrationName.isEmpty else {
            print("❌ No name entered")
            return
        }
        
        cameraManager.startRegistration(name: registrationName, frameCount: 30)
        registrationName = ""
    }
}

struct CameraPreviewView: View {
    let image: UIImage?
    let faces: [FaceLandmarker.DetectedFace]
    let results: [(name: String, similarity: Float, boundingBox: CGRect)]
    let displayMode: DisplayMode
    
    var body: some View {
        GeometryReader { geometry in
            ZStack {
                if let image = image {
                    Image(uiImage: image)
                        .resizable()
                        .aspectRatio(contentMode: .fill)
                        .frame(width: geometry.size.width, height: geometry.size.height)
                } else {
                    Color.black
                }
                
                // 顔の描画
                ForEach(0..<faces.count, id: \.self) { index in
                    let face = faces[index]
                    let result = index < results.count ? results[index] : nil
                    let color = (result?.name ?? "Unknown") == "Unknown" ? Color.red : Color.green
                    
                    // 表示モードに応じた描画
                    switch displayMode {
                    case .none:
                        EmptyView()
                        
                    case .boundingBox:
                        BoundingBoxView(
                            box: face.boundingBox,
                            imageSize: image?.size ?? .zero,
                            viewSize: geometry.size,
                            color: color,
                            label: result.map { "\($0.name) (\(String(format: "%.2f", $0.similarity)))" }
                        )
                        
                    case .contour:
                        ContourView(
                            landmarks: face.landmarks,
                            imageSize: image?.size ?? .zero,
                            viewSize: geometry.size,
                            color: color,
                            label: result.map { "\($0.name) (\(String(format: "%.2f", $0.similarity)))" }
                        )
                        
                    case .points:
                        PointsView(
                            landmarks: face.landmarks,
                            imageSize: image?.size ?? .zero,
                            viewSize: geometry.size,
                            color: color
                        )
                        
                    case .mesh:
                        MeshView(
                            landmarks: face.landmarks,
                            imageSize: image?.size ?? .zero,
                            viewSize: geometry.size,
                            color: color
                        )
                    }
                }
            }
        }
    }
}

// バウンディングボックス表示
struct BoundingBoxView: View {
    let box: CGRect
    let imageSize: CGSize
    let viewSize: CGSize
    let color: Color
    let label: String?
    
    var body: some View {
        let converted = convertBoundingBox(box, imageSize: imageSize, viewSize: viewSize)
        
        ZStack {
            Rectangle()
                .stroke(color, lineWidth: 3)
                .frame(width: converted.width, height: converted.height)
                .position(x: converted.midX, y: converted.midY)
            
            if let label = label {
                Text(label)
                    .font(.caption)
                    .foregroundColor(.white)
                    .padding(4)
                    .background(color)
                    .cornerRadius(4)
                    .position(x: converted.midX, y: converted.minY - 15)
            }
        }
    }
    
    private func convertBoundingBox(_ box: CGRect, imageSize: CGSize, viewSize: CGSize) -> CGRect {
        guard imageSize.width > 0, imageSize.height > 0 else { return .zero }
        
        let scaleX = viewSize.width / imageSize.width
        let scaleY = viewSize.height / imageSize.height
        let scale = max(scaleX, scaleY)
        
        let scaledWidth = imageSize.width * scale
        let scaledHeight = imageSize.height * scale
        let offsetX = (scaledWidth - viewSize.width) / 2
        let offsetY = (scaledHeight - viewSize.height) / 2
        
        return CGRect(
            x: box.origin.x * scale - offsetX,
            y: box.origin.y * scale - offsetY,
            width: box.width * scale,
            height: box.height * scale
        )
    }
}

// 輪郭表示
struct ContourView: View {
    let landmarks: [CGPoint]
    let imageSize: CGSize
    let viewSize: CGSize
    let color: Color
    let label: String?
    
    var body: some View {
        Canvas { context, size in
            guard landmarks.count >= 468 else { return }
            
            let convertedLandmarks = landmarks.map { convertPoint($0, imageSize: imageSize, viewSize: viewSize) }
            
            // 顔の輪郭
            drawPath(context: context, points: convertedLandmarks, indices: FaceLandmarker.faceOvalIndices, color: color, closed: true)
            
            // 左目
            drawPath(context: context, points: convertedLandmarks, indices: FaceLandmarker.leftEyeIndices, color: color, closed: true)
            
            // 右目
            drawPath(context: context, points: convertedLandmarks, indices: FaceLandmarker.rightEyeIndices, color: color, closed: true)
            
            // 外側の唇
            drawPath(context: context, points: convertedLandmarks, indices: FaceLandmarker.lipsOuterIndices, color: color, closed: true)
            
            // 左眉
            drawPath(context: context, points: convertedLandmarks, indices: FaceLandmarker.leftEyebrowIndices, color: color, closed: false)
            
            // 右眉
            drawPath(context: context, points: convertedLandmarks, indices: FaceLandmarker.rightEyebrowIndices, color: color, closed: false)
            
            // 鼻
            drawPath(context: context, points: convertedLandmarks, indices: FaceLandmarker.noseIndices, color: color, closed: false)
        }
        
        // ラベル
        if let label = label, landmarks.count >= 10 {
            let topPoint = convertPoint(landmarks[10], imageSize: imageSize, viewSize: viewSize)
            Text(label)
                .font(.caption)
                .foregroundColor(.white)
                .padding(4)
                .background(color)
                .cornerRadius(4)
                .position(x: topPoint.x, y: topPoint.y - 30)
        }
    }
    
    private func drawPath(context: GraphicsContext, points: [CGPoint], indices: [Int], color: Color, closed: Bool) {
        var path = Path()
        var first = true
        
        for index in indices {
            guard index < points.count else { continue }
            let point = points[index]
            
            if first {
                path.move(to: point)
                first = false
            } else {
                path.addLine(to: point)
            }
        }
        
        if closed {
            path.closeSubpath()
        }
        
        context.stroke(path, with: .color(color), lineWidth: 2)
    }
    
    private func convertPoint(_ point: CGPoint, imageSize: CGSize, viewSize: CGSize) -> CGPoint {
        guard imageSize.width > 0, imageSize.height > 0 else { return .zero }
        
        let scaleX = viewSize.width / imageSize.width
        let scaleY = viewSize.height / imageSize.height
        let scale = max(scaleX, scaleY)
        
        let scaledWidth = imageSize.width * scale
        let scaledHeight = imageSize.height * scale
        let offsetX = (scaledWidth - viewSize.width) / 2
        let offsetY = (scaledHeight - viewSize.height) / 2
        
        return CGPoint(
            x: point.x * scale - offsetX,
            y: point.y * scale - offsetY
        )
    }
}

// 全点表示
struct PointsView: View {
    let landmarks: [CGPoint]
    let imageSize: CGSize
    let viewSize: CGSize
    let color: Color
    
    var body: some View {
        Canvas { context, size in
            for landmark in landmarks {
                let point = convertPoint(landmark, imageSize: imageSize, viewSize: viewSize)
                let rect = CGRect(x: point.x - 1.5, y: point.y - 1.5, width: 3, height: 3)
                context.fill(Path(ellipseIn: rect), with: .color(color))
            }
        }
    }
    
    private func convertPoint(_ point: CGPoint, imageSize: CGSize, viewSize: CGSize) -> CGPoint {
        guard imageSize.width > 0, imageSize.height > 0 else { return .zero }
        
        let scaleX = viewSize.width / imageSize.width
        let scaleY = viewSize.height / imageSize.height
        let scale = max(scaleX, scaleY)
        
        let scaledWidth = imageSize.width * scale
        let scaledHeight = imageSize.height * scale
        let offsetX = (scaledWidth - viewSize.width) / 2
        let offsetY = (scaledHeight - viewSize.height) / 2
        
        return CGPoint(
            x: point.x * scale - offsetX,
            y: point.y * scale - offsetY
        )
    }
}

// メッシュ表示
struct MeshView: View {
    let landmarks: [CGPoint]
    let imageSize: CGSize
    let viewSize: CGSize
    let color: Color
    
    // MediaPipe Face Mesh の三角形インデックス（簡略版）
    static let triangles: [[Int]] = [
        [127, 34, 139], [11, 0, 37], [232, 231, 120], [72, 37, 39],
        [128, 121, 47], [232, 121, 128], [104, 69, 67], [175, 171, 148],
        [157, 154, 155], [118, 50, 101], [73, 39, 40], [9, 151, 108],
        [48, 115, 131], [194, 204, 211], [74, 40, 185], [80, 42, 183],
        [40, 92, 186], [230, 229, 118], [202, 212, 214], [83, 18, 17],
        [76, 61, 146], [160, 29, 30], [56, 157, 173], [106, 204, 194],
        [135, 214, 192], [203, 165, 98], [21, 71, 68], [51, 45, 4],
        [144, 24, 23], [77, 146, 91], [205, 50, 187], [201, 200, 18],
        [91, 106, 182], [90, 91, 181], [85, 84, 17], [206, 203, 36]
    ]
    
    var body: some View {
        Canvas { context, size in
            guard landmarks.count >= 468 else { return }
            
            let convertedLandmarks = landmarks.map { convertPoint($0, imageSize: imageSize, viewSize: viewSize) }
            
            for triangle in MeshView.triangles {
                guard triangle.count == 3,
                      triangle[0] < convertedLandmarks.count,
                      triangle[1] < convertedLandmarks.count,
                      triangle[2] < convertedLandmarks.count else { continue }
                
                var path = Path()
                path.move(to: convertedLandmarks[triangle[0]])
                path.addLine(to: convertedLandmarks[triangle[1]])
                path.addLine(to: convertedLandmarks[triangle[2]])
                path.closeSubpath()
                
                context.stroke(path, with: .color(color.opacity(0.5)), lineWidth: 0.5)
            }
        }
    }
    
    private func convertPoint(_ point: CGPoint, imageSize: CGSize, viewSize: CGSize) -> CGPoint {
        guard imageSize.width > 0, imageSize.height > 0 else { return .zero }
        
        let scaleX = viewSize.width / imageSize.width
        let scaleY = viewSize.height / imageSize.height
        let scale = max(scaleX, scaleY)
        
        let scaledWidth = imageSize.width * scale
        let scaledHeight = imageSize.height * scale
        let offsetX = (scaledWidth - viewSize.width) / 2
        let offsetY = (scaledHeight - viewSize.height) / 2
        
        return CGPoint(
            x: point.x * scale - offsetX,
            y: point.y * scale - offsetY
        )
    }
}

#Preview {
    ContentView()
}
