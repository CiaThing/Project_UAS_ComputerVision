from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import torch
from PIL import Image
from torchvision import transforms, models
import torch.nn as nn

# Inisialisasi model pre-trained
model = models.resnet18(weights='IMAGENET1K_V1')

# Menyesuaikan layer terakhir (fc) dengan jumlah kelas di checkpoint
num_classes = 6
model.fc = nn.Linear(model.fc.in_features, num_classes)

# Muat checkpoint
checkpoint = torch.load("model_terbaik_1.pth", map_location=torch.device('cpu'))
model.load_state_dict(checkpoint['model_state_dict'])

# Mode evaluasi
model.eval()

# Pindahkan model ke GPU jika tersedia
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)

# Daftar nama kelas
class_names = ["harimau", "black_panther", "cheetah", "jaguar", "singa", "lynx"]

# Transformasi gambar sesuai permintaan
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Fungsi prediksi
def predict_image(image, model, transform, class_names):
    image = transform(image)
    image = image.unsqueeze(0).to(device)
    model = model.to(device)

    model.eval()
    with torch.no_grad():
        outputs = model(image)
        _, predicted = torch.max(outputs, 1)
        confidence = torch.nn.functional.softmax(outputs, dim=1)[0][predicted].item()

    return {
        "class": class_names[predicted.item()],
        "confidence": confidence
    }

# Inisialisasi aplikasi Flask
app = Flask(__name__)
CORS(app)

@app.route('/')
def index():
    return render_template('index.html')  # Pastikan file ini ada di folder 'templates'

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({"error": "No file part"}), 400

    file = request.files['image']
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400

    try:
        image = Image.open(file.stream).convert('RGB')
        result = predict_image(image, model, transform, class_names)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='127.0.0.1', port=5000, threaded=True, use_reloader=False)
