# CPU image for the `check` and `smoke` tiers. The GPU tiers run in the CUDA
# environments described in README.md, not in this image.
FROM rust:1.96.0-bookworm AS build
WORKDIR /artifact
COPY Cargo.toml Cargo.lock rust-toolchain.toml ./
COPY src ./src
COPY tests ./tests
RUN cargo build --locked --release

# The full Python image carries git and a C toolchain, which the checks need;
# numpy and CPU torch are what the protocol tests import.
FROM python:3.12-bookworm
RUN pip install --no-cache-dir "numpy==2.5.1" \
    && pip install --no-cache-dir "torch==2.9.1" --index-url https://download.pytorch.org/whl/cpu
COPY --from=build /usr/local/rustup /usr/local/rustup
COPY --from=build /usr/local/cargo /usr/local/cargo
ENV RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo \
    PATH=/usr/local/cargo/bin:$PATH \
    PYTHONUNBUFFERED=1
WORKDIR /artifact
COPY . .
CMD ["python3", "scripts/reproduce.py", "smoke"]
