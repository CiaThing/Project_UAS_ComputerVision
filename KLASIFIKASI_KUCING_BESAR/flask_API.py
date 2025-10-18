import torch
from PIL import Image
from torchvision import transforms, models
from flask import Flask, request, jsonify
from flask_cors import CORS
import torch.nn as nn

# Inisialisasi model pre-trained
model = models.resnet18(weights='IMAGENET1K_V1')

# Menyesuaikan layer terakhir (fc) dengan jumlah kelas di checkpoint
num_classes = 6  # Jumlah kelas sesuai dengan checkpoint Anda
model.fc = nn.Linear(model.fc.in_features, num_classes)

# Muat checkpoint
checkpoint = torch.load("model_terbaik_1.pth", map_location=torch.device('cpu'))  # Pastikan path benar
model.load_state_dict(checkpoint['model_state_dict'])

# Mode evaluasi
model.eval()

# Pindahkan model ke GPU jika tersedia
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)

# Daftar nama kelas
class_names = [
    "harimau", 
    "black_panther", 
    "cheetah", 
    "jaguar", 
    "singa",
    "lynx"
]  # Sesuaikan dengan nama kelas Anda

# Transformasi gambar sesuai permintaan
transform = transforms.Compose([
    transforms.Resize((224, 224)),  # Resize gambar ke ukuran 224x224
    transforms.ToTensor(),          # Ubah gambar menjadi tensor PyTorch
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])  # Normalisasi sesuai model pretrained
])

# Fungsi prediksi
def predict_image(image, model, transform, class_names):
    """
    Fungsi untuk memprediksi kelas gambar menggunakan model PyTorch.

    Parameters:
    - image (PIL.Image): Gambar dalam format PIL.Image.
    - model (torch.nn.Module): Model PyTorch yang sudah terlatih.
    - transform (torchvision.transforms.Compose): Transformasi gambar yang sesuai dengan model.
    - class_names (list): Daftar nama kelas sesuai urutan output model.

    Returns:
    - dict: Hasil prediksi dengan format {'class': str, 'confidence': float}.
    """
    # Transformasi gambar
    image = transform(image)

    # Menambahkan dimensi batch (batch size = 1)
    image = image.unsqueeze(0)

    # Pindahkan ke perangkat GPU/CPU
    image = image.to(device)
    model = model.to(device)

    # Mode evaluasi
    model.eval()
    with torch.no_grad():
        outputs = model(image)
        _, predicted = torch.max(outputs, 1)
        confidence = torch.nn.functional.softmax(outputs, dim=1)[0][predicted].item()

    # Mengembalikan hasil prediksi
    return {
        "class": class_names[predicted.item()],
        "confidence": confidence
    }

# Inisialisasi aplikasi Flask
app = Flask(__name__)
CORS(app)

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({"error": "No file part"}), 400

    file = request.files['image']
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400

    try:
        # Load gambar dari request
        image = Image.open(file.stream).convert('RGB')

        # Panggil fungsi prediksi
        result = predict_image(image, model, transform, class_names)

        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(
        debug=True,          # Aktifkan mode debug
        host='127.0.0.1',     # Agar dapat diakses di jaringan lokal
        port=5000,          # Gunakan port 8080
        threaded=True,      # Mengaktifkan multithreading
        use_reloader=False  # Nonaktifkan otomatis reload
    )

