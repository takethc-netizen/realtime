import SwiftUI

struct SettingsView: View {
    @ObservedObject var cameraManager: CameraManager
    @Environment(\.dismiss) var dismiss
    
    var body: some View {
        NavigationView {
            Form {
                Section(header: Text("表示設定")) {
                    Picker("顔の表示", selection: $cameraManager.displayMode) {
                        ForEach(DisplayMode.allCases, id: \.self) { mode in
                            Text(mode.rawValue).tag(mode)
                        }
                    }
                }
                
                Section(header: Text("マスク設定")) {
                    Toggle("マスクを有効化", isOn: $cameraManager.isMaskEnabled)
                    
                    if cameraManager.isMaskEnabled {
                        Picker("マスクの種類", selection: $cameraManager.currentMaskName) {
                            Text("写真マスク").tag("photo")
                            Text("モザイクマスク").tag("blur")
                        }
                        .onChange(of: cameraManager.currentMaskName) { _, newValue in
                            cameraManager.setMask(name: newValue)
                        }
                    }
                }
                
                Section(header: Text("認識設定")) {
                    Picker("識別モード", selection: $cameraManager.recognitionMode) {
                        ForEach(RecognitionMode.allCases, id: \.self) { mode in
                            Text(mode.rawValue).tag(mode)
                        }
                    }
                    .pickerStyle(.menu)
                    
                    HStack {
                        Text("登録者数")
                        Spacer()
                        Text("\(cameraManager.faceRecognizer.database.count) 人")
                            .foregroundColor(.secondary)
                    }
                    
                    HStack {
                        Text("有効な登録者")
                        Spacer()
                        let enabledCount = cameraManager.faceRecognizer.database.values.filter { $0.isEnabled }.count
                        Text("\(enabledCount) 人")
                            .foregroundColor(.secondary)
                    }
                    
                    Text("`3D構造のみ` と `5点 + 3D構造` は、新規登録または再登録した人ほど効果が出やすいです。")
                        .font(.caption)
                        .foregroundColor(.secondary)
                }
                
                Section(header: Text("情報")) {
                    HStack {
                        Text("バージョン")
                        Spacer()
                        Text("1.0.0")
                            .foregroundColor(.secondary)
                    }
                }
            }
            .navigationTitle("設定")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .navigationBarTrailing) {
                    Button("完了") {
                        dismiss()
                    }
                }
            }
        }
    }
}
