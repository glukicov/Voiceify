FROM vllm/vllm-openai:v0.33.0

COPY serve.sh /usr/local/bin/serve.sh
RUN chmod +x /usr/local/bin/serve.sh

ENV PORT=8000
ENTRYPOINT ["/usr/local/bin/serve.sh"]
