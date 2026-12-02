FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir numpy==2.2.6 pillow==11.3.0
RUN pip install --no-cache-dir av==16.1.0 opencv-python-headless==4.12.0.88
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
COPY rife/*.py rife/flownet.pkl rife/LICENSE ./rife/
COPY rife/model/ ./rife/model/
COPY order.py blocks.py scale-head.npz preview_direction.py scale_direction.py ./
COPY joins.py join-model.npz second-model.npz ./
COPY codec.py trajectory.py cues.py playback.py direction-rule.npz corroboration.npz ./
COPY encoding_candidate.py metadata_order.py ./
CMD ["python", "metadata_order.py", "/frames"]
