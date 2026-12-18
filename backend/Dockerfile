FROM python:3.12-slim
WORKDIR /srv
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/matplotlib
COPY backend/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r /tmp/requirements.txt
COPY backend/ backend/
COPY models/ models/
COPY samples/ samples/
COPY results/*.png results/
RUN useradd -m inspector && mkdir /srv/data && chown inspector /srv/data
USER inspector
CMD ["uvicorn","backend.app:app","--host","0.0.0.0","--port","8000"]
