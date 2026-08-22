FROM tensorflow/tensorflow:2.15.0-gpu

WORKDIR /workspace/Federated_Chest_XRay_Classification

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

ENV PYTHONUNBUFFERED=1
ENV TF_FORCE_GPU_ALLOW_GROWTH=true
ENV TF_DETERMINISTIC_OPS=1

CMD ["bash"]

