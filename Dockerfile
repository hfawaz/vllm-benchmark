FROM vllm/vllm-openai-cpu:v0.36.0-x86_64

COPY requirements.txt /tmp/vllm-benchmark-requirements.txt
RUN python -m pip freeze | grep '^opentelemetry-' > /tmp/vllm-benchmark-constraints.txt \
    && python -m pip install --no-cache-dir \
        -c /tmp/vllm-benchmark-constraints.txt \
        -r /tmp/vllm-benchmark-requirements.txt

WORKDIR /work
ENV HOME=/tmp USER=benchmark LOGNAME=benchmark
ENTRYPOINT ["python", "/work/benchmark.py"]
CMD ["--config", "/work/benchmark.yaml"]
