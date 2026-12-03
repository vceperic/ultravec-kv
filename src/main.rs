use std::{env, fs};

use anyhow::{bail, Context, Result};
use ultravec_kv::{
    f16, k8v4, k8v4g16, k8v4h128, k8v4h128s8, k8v4h128s8i5,
    layout::KvRecordLayout,
    protected::{KeyRecord, ProtectedKeyCodec, ValueCodec, ValueRecord},
    trellis::TrellisCodec,
};

fn main() -> Result<()> {
    let args: Vec<String> = env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("layout") => layout(&args[2..]),
        Some("trellis-tables") => trellis_tables(&args[2..]),
        Some("encode-int-pages") => encode_int_pages(&args[2..]),
        Some("encode-bf16-r0") => encode_bf16_r0(&args[2..]),
        Some("decode-f32-r0") => decode_f32_r0(&args[2..]),
        Some("help") | Some("--help") | Some("-h") | None => {
            usage();
            Ok(())
        }
        Some(command) => bail!("unknown command {command:?}"),
    }
}

fn read_layout(path: &str) -> Result<KvRecordLayout> {
    let source = fs::read_to_string(path).with_context(|| format!("read {path}"))?;
    let layout: KvRecordLayout = serde_json::from_str(&source).context("parse layout JSON")?;
    layout.validate().map_err(anyhow::Error::msg)?;
    Ok(layout)
}

fn layout(args: &[String]) -> Result<()> {
    if args.len() != 2 {
        bail!("layout requires CONFIG.json TOKENS");
    }
    let layout = read_layout(&args[0])?;
    let tokens: usize = args[1].parse().context("TOKENS must be an integer")?;
    let report = layout.report(tokens).map_err(anyhow::Error::msg)?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

fn trellis_tables(args: &[String]) -> Result<()> {
    if args.len() != 3 {
        bail!("trellis-tables requires CONFIG.json k|v SEED");
    }
    let layout = read_layout(&args[0])?;
    let seed: u64 = args[2].parse().context("SEED must be an integer")?;
    let spec = match args[1].as_str() {
        "k" => layout.k.residual,
        "v" => layout.v.trellis,
        value => bail!("trellis kind must be k or v, got {value:?}"),
    };
    let codec = TrellisCodec::new(spec, seed).map_err(anyhow::Error::msg)?;
    let value = serde_json::json!({
        "format_version": layout.format_version,
        "arithmetic_order": layout.arithmetic_order,
        "spec": codec.spec(),
        "codebook_f32_bits": codec.codebook_bits(),
        "sign_bits": codec.sign_bits(),
    });
    println!("{}", serde_json::to_string_pretty(&value)?);
    Ok(())
}

fn r0_codecs(
    layout: &KvRecordLayout,
    k_seed: u64,
    v_seed: u64,
) -> Result<(ProtectedKeyCodec, ValueCodec)> {
    if layout.k.protected_rank != 0 || layout.k.head_dim != 128 || layout.v.head_dim != 128 {
        bail!("the rank-zero codec requires rank=0 and head_dim=128");
    }
    let key = ProtectedKeyCodec::from_metadata(layout.k.clone(), &[], k_seed)
        .map_err(anyhow::Error::msg)?;
    let value = ValueCodec::new(layout.v.clone(), v_seed).map_err(anyhow::Error::msg)?;
    Ok((key, value))
}

fn encode_rows(
    layout: &KvRecordLayout,
    key: &ProtectedKeyCodec,
    value: &ValueCodec,
    input_path: &str,
    output_path: &str,
) -> Result<()> {
    let input = fs::read(input_path).with_context(|| format!("read {input_path}"))?;
    let row_input_bytes = layout.k.head_dim * 2 * 2;
    if input.len() % row_input_bytes != 0 {
        bail!("input length is not a whole [K bf16 | V bf16] row");
    }
    // Rows are independent, and the Viterbi is the cost: encode them in parallel and
    // concatenate in order, so the output is byte-identical to encoding the rows one by one.
    use rayon::prelude::*;
    let records: Vec<Vec<u8>> = input
        .par_chunks_exact(row_input_bytes)
        .map(|row| -> Result<Vec<u8>> {
            let values: Vec<f32> = row
                .chunks_exact(2)
                .map(|bytes| f16::from_bf16(u16::from_le_bytes([bytes[0], bytes[1]])))
                .collect();
            let mut record = key
                .encode(&values[..layout.k.head_dim])
                .map_err(anyhow::Error::msg)?
                .serialize(&layout.k)
                .map_err(anyhow::Error::msg)?;
            record.extend_from_slice(
                &value
                    .encode(&values[layout.k.head_dim..])
                    .map_err(anyhow::Error::msg)?
                    .serialize(&layout.v)
                    .map_err(anyhow::Error::msg)?,
            );
            Ok(record)
        })
        .collect::<Result<Vec<_>>>()?;
    let output: Vec<u8> = records.concat();
    fs::write(output_path, output).with_context(|| format!("write {output_path}"))?;
    Ok(())
}

fn decode_rows(
    layout: &KvRecordLayout,
    key: &ProtectedKeyCodec,
    value: &ValueCodec,
    input_path: &str,
    output_path: &str,
) -> Result<()> {
    let input = fs::read(input_path).with_context(|| format!("read {input_path}"))?;
    let slot_bytes = layout.k.row_bytes() + layout.v.row_bytes();
    if input.len() % slot_bytes != 0 {
        bail!("input length is not a whole [K record | V record] row");
    }
    let mut output = Vec::with_capacity(input.len() / slot_bytes * layout.k.head_dim * 2 * 4);
    for slot in input.chunks_exact(slot_bytes) {
        let key_record = KeyRecord::deserialize(&slot[..layout.k.row_bytes()], &layout.k)
            .map_err(anyhow::Error::msg)?;
        let value_record = ValueRecord::deserialize(&slot[layout.k.row_bytes()..], &layout.v)
            .map_err(anyhow::Error::msg)?;
        for decoded in [
            key.decode(&key_record).map_err(anyhow::Error::msg)?,
            value.decode(&value_record).map_err(anyhow::Error::msg)?,
        ] {
            for scalar in decoded {
                output.extend_from_slice(&scalar.to_le_bytes());
            }
        }
    }
    fs::write(output_path, output).with_context(|| format!("write {output_path}"))?;
    Ok(())
}

fn encode_int_pages(args: &[String]) -> Result<()> {
    if args.len() != 5 {
        bail!("encode-int-pages requires k8v4|g16|h128|h128s8|h128s8i5 TOKENS KV_HEADS INPUT_BF16.bin OUTPUT.bin");
    }
    let tokens: usize = args[1].parse().context("TOKENS must be an integer")?;
    let kv_heads: usize = args[2].parse().context("KV_HEADS must be an integer")?;
    let raw = fs::read(&args[3]).with_context(|| format!("read {}", args[3]))?;
    if raw.len() % 2 != 0 {
        bail!("bf16 input has an odd byte count");
    }
    let input: Vec<u16> = raw
        .chunks_exact(2)
        .map(|bytes| u16::from_le_bytes([bytes[0], bytes[1]]))
        .collect();
    // The H128 pages are written as the serving path writes them: keys rotated here,
    // values already in the rotated basis (the weight-fold contract).
    let pages = match args[0].as_str() {
        "k8v4" => k8v4::encode_pages_bf16(&input, tokens, kv_heads),
        "g16" => k8v4g16::encode_pages_bf16(&input, tokens, kv_heads),
        "h128" => k8v4h128::encode_serving_pages_bf16(&input, tokens, kv_heads),
        "h128s8" => k8v4h128s8::encode_serving_pages_bf16(&input, tokens, kv_heads),
        "h128s8i5" => k8v4h128s8i5::encode_serving_pages_bf16(&input, tokens, kv_heads),
        other => bail!("unknown int page {other:?}"),
    }
    .map_err(anyhow::Error::msg)?;
    fs::write(&args[4], pages).with_context(|| format!("write {}", args[4]))?;
    Ok(())
}

fn encode_bf16_r0(args: &[String]) -> Result<()> {
    if args.len() != 5 {
        bail!("encode-bf16-r0 requires CONFIG.json K_SEED V_SEED INPUT.bin OUTPUT.bin");
    }
    let layout = read_layout(&args[0])?;
    let k_seed: u64 = args[1].parse().context("K_SEED must be an integer")?;
    let v_seed: u64 = args[2].parse().context("V_SEED must be an integer")?;
    let (key, value) = r0_codecs(&layout, k_seed, v_seed)?;
    encode_rows(&layout, &key, &value, &args[3], &args[4])
}

fn decode_f32_r0(args: &[String]) -> Result<()> {
    if args.len() != 5 {
        bail!("decode-f32-r0 requires CONFIG.json K_SEED V_SEED INPUT.bin OUTPUT.bin");
    }
    let layout = read_layout(&args[0])?;
    let k_seed: u64 = args[1].parse().context("K_SEED must be an integer")?;
    let v_seed: u64 = args[2].parse().context("V_SEED must be an integer")?;
    let (key, value) = r0_codecs(&layout, k_seed, v_seed)?;
    decode_rows(&layout, &key, &value, &args[3], &args[4])
}

fn usage() {
    eprintln!(
        "UltraVec-KV reference artifact\n\n\
         ultravec-kv layout CONFIG.json TOKENS\n\
         ultravec-kv trellis-tables CONFIG.json k|v SEED\n\
         ultravec-kv encode-int-pages k8v4|g16|h128|h128s8|h128s8i5 TOKENS KV_HEADS INPUT_BF16.bin OUTPUT.bin\n\
         ultravec-kv encode-bf16-r0 CONFIG.json K_SEED V_SEED INPUT.bin OUTPUT.bin\n\
         ultravec-kv decode-f32-r0 CONFIG.json K_SEED V_SEED INPUT.bin OUTPUT.bin"
    );
}
