import SwiftUI

struct PersonListView: View {
    @ObservedObject var faceRecognizer: FaceRecognizer
    @ObservedObject var cameraManager: CameraManager
    @Environment(\.dismiss) var dismiss
    
    @State private var showingDeleteConfirm = false
    @State private var personToDelete = ""
    
    private var sortedNames: [String] {
        faceRecognizer.database.keys.sorted()
    }
    
    var body: some View {
        NavigationView {
            List {
                if sortedNames.isEmpty {
                    Text("登録者がいません")
                        .foregroundColor(.gray)
                } else {
                    ForEach(sortedNames, id: \.self) { name in
                        if let person = faceRecognizer.database[name] {
                            NavigationLink {
                                PersonDetailView(
                                    name: name,
                                    faceRecognizer: faceRecognizer,
                                    onStartReregistration: {
                                        startReregistration(for: name)
                                    },
                                    onDelete: {
                                        personToDelete = name
                                        showingDeleteConfirm = true
                                    }
                                )
                            } label: {
                                PersonSummaryRow(
                                    name: name,
                                    person: person,
                                    previewImage: faceRecognizer.previewImage(for: name)
                                )
                            }
                        }
                    }
                }
            }
            .navigationTitle("登録者一覧")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .navigationBarLeading) {
                    Button("閉じる") {
                        dismiss()
                    }
                }
            }
        }
        .alert("削除確認", isPresented: $showingDeleteConfirm) {
            Button("削除", role: .destructive) {
                faceRecognizer.deletePerson(name: personToDelete)
            }
            Button("キャンセル", role: .cancel) {}
        } message: {
            Text("\(personToDelete) を削除しますか？\nこの操作は取り消せません。")
        }
    }
    
    private func startReregistration(for name: String) {
        dismiss()
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) {
            cameraManager.startRegistration(name: name, frameCount: 30)
        }
    }
}

struct PersonSummaryRow: View {
    let name: String
    let person: PersonData
    let previewImage: UIImage?
    
    private var maskSummary: String {
        if person.customMaskImageBase64 != nil {
            return "写真"
        }
        return MaskRenderer.displayName(for: person.assignedMaskName ?? "none")
    }
    
    var body: some View {
        HStack(spacing: 12) {
            Group {
                if let previewImage {
                    Image(uiImage: previewImage)
                        .resizable()
                        .scaledToFill()
                } else {
                    Image(systemName: "person.crop.square")
                        .resizable()
                        .scaledToFit()
                        .padding(12)
                        .foregroundColor(.secondary)
                }
            }
            .frame(width: 56, height: 56)
            .background(Color.secondary.opacity(0.12))
            .clipShape(RoundedRectangle(cornerRadius: 12))
            
            VStack(alignment: .leading, spacing: 4) {
                HStack {
                    Text(name)
                        .font(.headline)
                        .foregroundColor(person.isEnabled ? .primary : .gray)
                    
                    if !person.isEnabled {
                        Text("OFF")
                            .font(.caption2)
                            .foregroundColor(.gray)
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .background(Color.gray.opacity(0.15))
                            .clipShape(Capsule())
                    }
                }
                
                Text("\(person.embeddings.count) 枚 / \(person.embeddings.first?.count ?? 0) 次元")
                    .font(.caption)
                    .foregroundColor(.secondary)
                
                Text("マスク: \(maskSummary)")
                    .font(.caption)
                    .foregroundColor(.secondary)
                
                Text("サンプル: \(person.registrationSamples.count) 枚")
                    .font(.caption)
                    .foregroundColor(.secondary)
            }
        }
        .padding(.vertical, 4)
    }
}
