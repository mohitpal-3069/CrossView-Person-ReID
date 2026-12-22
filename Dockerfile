FROM python:3.12-slim
WORKDIR /project
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py reid.py ./
COPY artifacts/ artifacts/
COPY demo.zip ./
RUN mkdir demo && chown 10001 demo
COPY .streamlit/ .streamlit/
ENV HOME=/tmp
USER 10001
EXPOSE 8501
CMD ["python","-m","streamlit","run","app.py","--server.address=0.0.0.0","--server.headless=true","--browser.gatherUsageStats=false"]
