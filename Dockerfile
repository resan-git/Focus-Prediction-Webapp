# base image
FROM python:3.12-slim

#fix the location for for work in container
WORKDIR /app

#copy and install requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

#copy all other codes
COPY . .

#run the application
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]