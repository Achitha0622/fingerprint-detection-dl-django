
from django.contrib.auth.models import User
from django.contrib.auth import authenticate,login,logout
from django.urls import reverse
from django.http import HttpResponse
from tensorflow.keras.preprocessing import image
import tensorflow as tf
import numpy as np
import os
import pandas as pd
import pickle
import io
from django.conf import settings
from django.shortcuts import render,redirect
import cv2
from django.shortcuts import render, redirect
from django.contrib import messages
from django.contrib.auth.decorators import login_required

model_path = os.path.join(settings.BASE_DIR, 'predictor', 'my_model.h5')
model = tf.keras.models.load_model(model_path)
IMG_SIZE = (224, 224)
# Create your views here.
print("Model expected input shape:", model.input_shape)
# Example class labels (replace with your actual labels)
class_labels = ['A+', 'A-', 'B+', 'B-', 'AB+', 'AB-', 'O+', 'O-']

def is_fingerprint(img_array):
    """
    Basic fingerprint detection filter using OpenCV:
    - Convert to grayscale
    - Apply GaussianBlur
    - Use Canny edge detection
    - Check if there are enough edges indicating fingerprint ridges
    """
    gray = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    edge_pixels = np.sum(edges > 0)
    total_pixels = edges.shape[0] * edges.shape[1]
    edge_ratio = edge_pixels / total_pixels


 # Threshold: fingerprints have 0.05 - 0.15 edge ratio typically
    return 0.02 < edge_ratio < 0.20

def home_view(request):
    return render(request, 'index.html')
@login_required(login_url='login_view')
def predict_blood_group(request):
    if request.method == 'POST' and request.FILES.get('image'):
        img_file = request.FILES['image']
        file_bytes = np.asarray(bytearray(img_file.read()), dtype=np.uint8)
        img_array = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        print(img_array)

        if img_array is None:
            messages.error(request, "Invalid image format. Please upload a valid fingerprint image.")
            return render(request, 'predict.html')

        #if not is_fingerprint(img_array):
            #messages.error(request, "Please upload a valid fingerprint image for blood group prediction.")
            #return render(request, 'predict.html')

        # Prepare for prediction
        img_resized = cv2.resize(img_array, IMG_SIZE)
        img_resized = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        img_array_exp = np.expand_dims(img_resized, axis=0) / 255.0

        predictions = model.predict(img_array_exp)
        predicted_class = np.argmax(predictions, axis=1)[0]
        result = class_labels[predicted_class]

        return render(request, 'result.html', {'result': result})

    return render(request, 'predict.html')



def login_view(request):
    if request.method == 'POST':
        # Add login logic (authentication)
        username = request.POST.get('username')
        password = request.POST.get('password')
        user = authenticate(request, username=username, password=password)
        if user is not None:
            login(request, user)  # dummy check
            return redirect('home_view')
        messages.error(request, "Invalid credentials")
    return render(request, 'login.html')

def register_view(request):
    if request.method == 'POST':
        username = request.POST.get('username')
        email = request.POST.get('email')
        password = request.POST.get('password')
        confirm_password = request.POST.get('confirm_password')

        if password != confirm_password:
            messages.error(request, "Passwords do not match.")
            return redirect('register_view')

        if User.objects.filter(username=username).exists():
            messages.error(request, "Username already exists.")
            return redirect('register_view')
        # Create the user
        user = User.objects.create_user(username=username, password=password)
        user.save()
        messages.success(request, "Registered successfully! Please log in.")
        return redirect('login_view')

    return render(request, 'signup.html')
def logout_view(request):
    logout(request)
    return redirect('login_view')
