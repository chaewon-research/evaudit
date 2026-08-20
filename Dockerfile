FROM python:3.12-slim
WORKDIR /opt/evaudit
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY . ./
CMD ["python", "verify_artifact.py"]
