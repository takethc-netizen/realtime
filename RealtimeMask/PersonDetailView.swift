import PhotosUI
import SwiftUI

struct PersonDetailView: View {
    let name: String
    @ObservedObject var faceRecognizer: FaceRecognizer
    let onStartReregistration: () -> Void
    let onDelete: () -> Void
    
    @Environment(\.dismiss) var dismiss
    
    @State private var isEnabled = true
    @State private var selectedMaskName = "none"
    @State private var selectedPhotoItem: PhotosPickerItem?
    @State private var customMaskPreview: UIImage?
    @State private var editingMaskImage: UIImage?
    @State private var showingMaskEditor = false
    
    private var assignableMaskNames: [String] {
        MaskRenderer.availableMaskNames.filter { $0 != "blur" }
    }
    
    private var registrationSamples: [FaceRecognizer.RegistrationSampleDisplay] {
        faceRecognizer.registrationSamples(for: name)
    }
    
    private var registrationSampleQualityCount: Int {
        registrationSamples.filter { $0.qualityScore != nil }.count
    }
    
    private var measuredEmbeddingDimensionText: String {
        let measured = faceRecognizer.measuredEmbeddingDimension
        return measured > 0 ? "\(measured)" : "未計測"
    }
    
    var body: some View {
        Group {
            if let person = faceRecognizer.database[name] {
                Form {
                    Section("プレビュー") {
                        HStack(spacing: 16) {
                            Group {
                                if let previewImage = faceRecognizer.previewImage(for: name) {
                                    Image(uiImage: previewImage)
                                        .resizable()
                                        .scaledToFill()
                                } else {
                                    Image(systemName: "person.crop.square")
                                        .resizable()
                                        .scaledToFit()
                                        .padding(20)
                                        .foregroundColor(.secondary)
                                }
                            }
                            .frame(width: 96, height: 96)
                            .background(Color.secondary.opacity(0.12))
                            .clipShape(RoundedRectangle(cornerRadius: 16))
                            
                            VStack(alignment: .leading, spacing: 8) {
                                Text(name)
                                    .font(.headline)
                                Text("登録 \(person.embeddings.count) 枚")
                                    .font(.subheadline)
                                    .foregroundColor(.secondary)
                                Text("サンプル表示 \(registrationSamples.count) 枚")
                                    .font(.caption)
                                    .foregroundColor(.secondary)
                                Text("未登録者は自動でぼかし")
                                    .font(.caption)
                                    .foregroundColor(.secondary)
                            }
                        }
                        .padding(.vertical, 4)
                    }
                    
                    Section("設定") {
                        Toggle("この人を認識対象にする", isOn: $isEnabled)
                            .onChange(of: isEnabled) { _, newValue in
                                faceRecognizer.setEnabled(name: name, enabled: newValue)
                            }
                        
                        Picker("この人の顔マスク", selection: $selectedMaskName) {
                            ForEach(assignableMaskNames, id: \.self) { maskName in
                                Text(MaskRenderer.displayName(for: maskName)).tag(maskName)
                            }
                        }
                        .onChange(of: selectedMaskName) { _, newValue in
                            let storedMaskName = newValue == "none" ? nil : newValue
                            faceRecognizer.setAssignedMask(name: name, maskName: storedMaskName)
                        }
                        
                        Text(customMaskPreview == nil ? "プリセットマスクを使用中" : "写真マスクが優先されます")
                            .font(.caption)
                            .foregroundColor(.secondary)
                    }
                    
                    Section("写真マスク") {
                        HStack(spacing: 16) {
                            CircularMaskThumbnail(image: customMaskPreview, size: 120)
                            .frame(width: 120, height: 120)
                            
                            VStack(alignment: .leading, spacing: 8) {
                                Text(customMaskPreview == nil ? "写真マスクなし" : "写真マスクあり")
                                    .font(.headline)
                                Text("顔輪郭の周りを円で隠し、その円の中に入る写真の見え方を編集できます。")
                                    .font(.caption)
                                    .foregroundColor(.secondary)
                            }
                        }
                        .padding(.vertical, 4)
                        
                        PhotosPicker(selection: $selectedPhotoItem, matching: .images) {
                            Label(customMaskPreview == nil ? "写真から追加" : "写真を変更", systemImage: "photo.on.rectangle")
                        }
                        
                        if customMaskPreview != nil {
                            Button("写真のトリミングを調整") {
                                editingMaskImage = customMaskPreview
                                showingMaskEditor = true
                            }
                            
                            Button("写真マスクを削除", role: .destructive) {
                                faceRecognizer.clearCustomMaskImage(name: name)
                                customMaskPreview = nil
                            }
                        }
                    }
                    
                    Section("登録サンプル") {
                        if registrationSamples.isEmpty {
                            Text("まだ保存されていません。再登録すると確認できます。")
                                .foregroundColor(.secondary)
                        } else {
                            Text("ここに表示している 112x112 の顔画像が、実際にモデルへ入力された alignedFace です。")
                                .font(.caption)
                                .foregroundColor(.secondary)
                            
                            LazyVGrid(columns: Array(repeating: GridItem(.flexible(), spacing: 8), count: 4), spacing: 8) {
                                ForEach(Array(registrationSamples.enumerated()), id: \.offset) { index, sample in
                                    VStack(spacing: 4) {
                                        Image(uiImage: sample.image)
                                            .resizable()
                                            .interpolation(.high)
                                            .scaledToFit()
                                            .frame(height: 72)
                                            .frame(maxWidth: .infinity)
                                            .background(Color.secondary.opacity(0.12))
                                            .clipShape(RoundedRectangle(cornerRadius: 10))
                                        
                                        Text("\(index + 1)")
                                            .font(.caption2)
                                            .foregroundColor(.secondary)
                                        
                                        Text(qualityText(for: sample.qualityScore))
                                            .font(.caption2)
                                            .foregroundColor(.secondary)
                                    }
                                }
                            }
                            .padding(.vertical, 4)
                        }
                    }
                    
                    Section("保存データ") {
                        LabeledContent("保存先", value: faceRecognizer.databasePathString())
                            .font(.caption)
                        
                        LabeledContent("モデル実測次元", value: measuredEmbeddingDimensionText)
                        LabeledContent("embedding 次元", value: "\(person.embeddings.first?.count ?? 0)")
                        LabeledContent("embedding 数", value: "\(person.embeddings.count)")
                        LabeledContent("登録サンプル", value: "\(registrationSamples.count)")
                        LabeledContent("quality 保存数", value: "\(registrationSampleQualityCount)")
                        LabeledContent("プレビュー画像", value: person.previewImageBase64 == nil ? "なし" : "あり")
                        LabeledContent("写真マスク", value: customMaskPreview == nil ? "なし" : "あり")
                    }
                    
                    Section("JSON 要約") {
                        ScrollView(.horizontal, showsIndicators: true) {
                            Text(faceRecognizer.prettyPrintedRecord(for: name))
                                .font(.system(.caption, design: .monospaced))
                                .textSelection(.enabled)
                                .frame(maxWidth: .infinity, alignment: .leading)
                        }
                    }
                    
                    Section("操作") {
                        Button("この人を再登録") {
                            onStartReregistration()
                        }
                        
                        Button("この人を削除", role: .destructive) {
                            onDelete()
                            dismiss()
                        }
                    }
                }
                .navigationTitle(name)
                .navigationBarTitleDisplayMode(.inline)
                .onAppear {
                    syncViewState(with: person)
                }
                .onChange(of: selectedPhotoItem) { _, newValue in
                    importCustomMask(from: newValue)
                }
                .sheet(isPresented: $showingMaskEditor, onDismiss: {
                    editingMaskImage = nil
                }) {
                    if let editingMaskImage {
                        CustomMaskEditorView(
                            sourceImage: editingMaskImage,
                            onCancel: {
                                showingMaskEditor = false
                            },
                            onSave: { editedImage in
                                faceRecognizer.setCustomMaskImage(name: name, image: editedImage)
                                customMaskPreview = faceRecognizer.customMaskImage(for: name)
                                showingMaskEditor = false
                            }
                        )
                    }
                }
            } else {
                Text("この登録者は見つかりません")
                    .foregroundColor(.secondary)
                    .navigationTitle("詳細")
                    .navigationBarTitleDisplayMode(.inline)
            }
        }
    }
    
    private func syncViewState(with person: PersonData) {
        isEnabled = person.isEnabled
        selectedMaskName = person.assignedMaskName ?? "none"
        customMaskPreview = faceRecognizer.customMaskImage(for: name)
    }
    
    private func importCustomMask(from item: PhotosPickerItem?) {
        guard let item else { return }
        
        Task {
            guard let data = try? await item.loadTransferable(type: Data.self),
                  let image = UIImage(data: data) else {
                await MainActor.run {
                    selectedPhotoItem = nil
                }
                return
            }
            
            await MainActor.run {
                editingMaskImage = image
                showingMaskEditor = true
                selectedPhotoItem = nil
            }
        }
    }
    
    private func qualityText(for qualityScore: Float?) -> String {
        guard let qualityScore else {
            return "Q 未保存"
        }
        return String(format: "Q %.2f", qualityScore)
    }
}

private struct CircularMaskThumbnail: View {
    let image: UIImage?
    let size: CGFloat
    
    var body: some View {
        ZStack {
            RoundedRectangle(cornerRadius: 16)
                .fill(Color.secondary.opacity(0.12))
            
            if let image {
                Image(uiImage: image)
                    .resizable()
                    .scaledToFill()
                    .frame(width: size * 0.86, height: size * 0.86)
                    .clipShape(Circle())
                    .overlay {
                        Circle()
                            .stroke(Color.white.opacity(0.25), lineWidth: 2)
                    }
            } else {
                Image(systemName: "photo")
                    .resizable()
                    .scaledToFit()
                    .padding(24)
                    .foregroundColor(.secondary)
            }
        }
        .frame(width: size, height: size)
        .clipShape(RoundedRectangle(cornerRadius: 16))
    }
}

private struct CustomMaskEditorView: View {
    let sourceImage: UIImage
    let onCancel: () -> Void
    let onSave: (UIImage) -> Void
    
    @State private var steadyScale: CGFloat = 1
    @State private var gestureScale: CGFloat = 1
    @State private var steadyOffset: CGSize = .zero
    @State private var gestureOffset: CGSize = .zero
    
    private var effectiveScale: CGFloat {
        clampScale(steadyScale * gestureScale)
    }
    
    private var effectiveOffset: CGSize {
        CGSize(
            width: steadyOffset.width + gestureOffset.width,
            height: steadyOffset.height + gestureOffset.height
        )
    }
    
    var body: some View {
        NavigationStack {
            GeometryReader { geometry in
                let side = max(220, min(geometry.size.width - 32, geometry.size.height - 220))
                
                VStack(spacing: 24) {
                    Spacer(minLength: 12)
                    
                    CircularCropCanvas(
                        image: sourceImage,
                        canvasSide: side,
                        scale: effectiveScale,
                        offset: clampedOffset(effectiveOffset, canvasSide: side, scale: effectiveScale),
                        onScaleChanged: { value in
                            gestureScale = value
                        },
                        onScaleEnded: { value in
                            steadyScale = clampScale(steadyScale * value)
                            gestureScale = 1
                            steadyOffset = clampedOffset(steadyOffset, canvasSide: side, scale: steadyScale)
                        },
                        onOffsetChanged: { value in
                            let proposed = CGSize(
                                width: steadyOffset.width + value.width,
                                height: steadyOffset.height + value.height
                            )
                            gestureOffset = CGSize(
                                width: clampedOffset(proposed, canvasSide: side, scale: effectiveScale).width - steadyOffset.width,
                                height: clampedOffset(proposed, canvasSide: side, scale: effectiveScale).height - steadyOffset.height
                            )
                        },
                        onOffsetEnded: { value in
                            let proposed = CGSize(
                                width: steadyOffset.width + value.width,
                                height: steadyOffset.height + value.height
                            )
                            steadyOffset = clampedOffset(proposed, canvasSide: side, scale: effectiveScale)
                            gestureOffset = .zero
                        }
                    )
                    
                    VStack(spacing: 8) {
                        Text("円の中に入る位置を調整")
                            .font(.headline)
                        Text("ドラッグで位置調整、ピンチで拡大縮小できます。保存するとこの見え方で顔に丸く貼り付きます。")
                            .font(.subheadline)
                            .foregroundColor(.secondary)
                            .multilineTextAlignment(.center)
                            .padding(.horizontal, 8)
                    }
                    
                    Button("リセット") {
                        steadyScale = 1
                        gestureScale = 1
                        steadyOffset = .zero
                        gestureOffset = .zero
                    }
                    .buttonStyle(.bordered)
                    
                    Spacer()
                }
                .padding(.horizontal, 16)
                .padding(.bottom, 24)
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .background(Color.black.ignoresSafeArea())
                .toolbar {
                    ToolbarItem(placement: .cancellationAction) {
                        Button("キャンセル") {
                            onCancel()
                        }
                    }
                    
                    ToolbarItem(placement: .confirmationAction) {
                        Button("保存") {
                            let finalOffset = clampedOffset(effectiveOffset, canvasSide: side, scale: effectiveScale)
                            let rendered = renderEditedImage(
                                canvasSide: side,
                                scale: effectiveScale,
                                offset: finalOffset
                            )
                            onSave(rendered)
                        }
                    }
                }
                .toolbarBackground(.black, for: .navigationBar)
                .toolbarColorScheme(.dark, for: .navigationBar)
            }
        }
    }
    
    private func clampScale(_ value: CGFloat) -> CGFloat {
        min(max(value, 1), 4)
    }
    
    private func baseFillSize(for canvasSide: CGFloat) -> CGSize {
        let imageSize = sourceImage.size
        guard imageSize.width > 0, imageSize.height > 0 else {
            return CGSize(width: canvasSide, height: canvasSide)
        }
        
        let fillScale = max(canvasSide / imageSize.width, canvasSide / imageSize.height)
        return CGSize(width: imageSize.width * fillScale, height: imageSize.height * fillScale)
    }
    
    private func clampedOffset(_ offset: CGSize, canvasSide: CGFloat, scale: CGFloat) -> CGSize {
        let baseSize = baseFillSize(for: canvasSide)
        let drawnWidth = baseSize.width * scale
        let drawnHeight = baseSize.height * scale
        let limitX = max(0, (drawnWidth - canvasSide) / 2)
        let limitY = max(0, (drawnHeight - canvasSide) / 2)
        
        return CGSize(
            width: min(max(offset.width, -limitX), limitX),
            height: min(max(offset.height, -limitY), limitY)
        )
    }
    
    private func renderEditedImage(canvasSide: CGFloat, scale: CGFloat, offset: CGSize) -> UIImage {
        let targetSide: CGFloat = 1024
        let renderScale = targetSide / max(canvasSide, 1)
        let baseSize = baseFillSize(for: targetSide)
        let drawSize = CGSize(width: baseSize.width * scale, height: baseSize.height * scale)
        let drawOffset = CGSize(width: offset.width * renderScale, height: offset.height * renderScale)
        let drawRect = CGRect(
            x: targetSide / 2 - drawSize.width / 2 + drawOffset.width,
            y: targetSide / 2 - drawSize.height / 2 + drawOffset.height,
            width: drawSize.width,
            height: drawSize.height
        )
        
        let format = UIGraphicsImageRendererFormat()
        format.scale = 1
        format.opaque = true
        let renderer = UIGraphicsImageRenderer(size: CGSize(width: targetSide, height: targetSide), format: format)
        
        return renderer.image { context in
            UIColor.black.setFill()
            context.fill(CGRect(x: 0, y: 0, width: targetSide, height: targetSide))
            sourceImage.draw(in: drawRect)
        }
    }
}

private struct CircularCropCanvas: View {
    let image: UIImage
    let canvasSide: CGFloat
    let scale: CGFloat
    let offset: CGSize
    let onScaleChanged: (CGFloat) -> Void
    let onScaleEnded: (CGFloat) -> Void
    let onOffsetChanged: (CGSize) -> Void
    let onOffsetEnded: (CGSize) -> Void
    
    var body: some View {
        let dragGesture = DragGesture()
            .onChanged { value in
                onOffsetChanged(value.translation)
            }
            .onEnded { value in
                onOffsetEnded(value.translation)
            }
        
        let magnificationGesture = MagnificationGesture()
            .onChanged { value in
                onScaleChanged(value)
            }
            .onEnded { value in
                onScaleEnded(value)
            }
        
        ZStack {
            Color.black
            
            Image(uiImage: image)
                .resizable()
                .scaledToFill()
                .frame(width: canvasSide, height: canvasSide)
                .scaleEffect(scale)
                .offset(offset)
            
            ZStack {
                Color.black.opacity(0.45)
                Circle()
                    .frame(width: canvasSide * 0.88, height: canvasSide * 0.88)
                    .blendMode(.destinationOut)
            }
            .compositingGroup()
            
            Circle()
                .stroke(Color.white, lineWidth: 3)
                .frame(width: canvasSide * 0.88, height: canvasSide * 0.88)
        }
        .frame(width: canvasSide, height: canvasSide)
        .clipShape(RoundedRectangle(cornerRadius: 24))
        .overlay {
            RoundedRectangle(cornerRadius: 24)
                .stroke(Color.white.opacity(0.12), lineWidth: 1)
        }
        .simultaneousGesture(dragGesture)
        .simultaneousGesture(magnificationGesture)
    }
}
