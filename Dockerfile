# Package a Linux release binary built for this architecture.
FROM debian:trixie-slim@sha256:8aa5a7bf5a1955bddbe7d74fcdd0b91ab30e74362a8b73af672b0481b35b44a0
COPY --chmod=0755 target/release/golem /usr/local/bin/golem
COPY LICENSE /usr/share/doc/golem/LICENSE
WORKDIR /work
USER 65532:65532
ENTRYPOINT ["/usr/local/bin/golem"]
CMD ["--help"]
