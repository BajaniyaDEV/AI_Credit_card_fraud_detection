FROM python:3.12-slim

WORKDIR /app
# requirements-lock.txt pins the exact versions the committed models were trained with,
# so a model trained on the host loads identically inside the container.
COPY requirements.txt requirements-lock.txt ./
RUN pip install --no-cache-dir -r requirements.txt -c requirements-lock.txt
COPY . .

EXPOSE 8000
# Model files and the dataset are not in git or in the image. On start, the bootstrap
# extracts creditcard.csv.zip and trains the approved model ONLY if the model file is
# missing (training split only; the test split is never scored). Mount ./models and
# ./data (see docker-compose.yml) so this happens once. If the bootstrap cannot run, the
# API still starts and GET /health explains what is missing.
CMD ["sh", "-c", "python scripts/bootstrap.py || echo '[bootstrap] Did not finish; starting the API without a model. See GET /health.'; exec uvicorn backend.main:app --host 0.0.0.0 --port 8000"]
