# b16-world 日本語README

RTX 5060 Ti 16 GBでリアルタイム生成(※)を実現した、インタラクティブ動画world
modelの推論エンジンです。[AppleのFastFrames](https://github.com/apple-aiml-research/ml-fastframes)と
[LingBot-World v2](https://github.com/robbyant/lingbot-world-v2) demo pipelineを
部品単位で参照し、CUDA graphs、SageAttention、rolling KV cache、KV refiner、
streaming pixel decoderを使います。

※16フレームのchunk生成を1秒未満で実現可能。1フレームずつストリーミング的に
生成するエンジンではなく、操作入力もchunk境界(16フレーム=1秒)ごとに反映されます。

![keyboard camera controlによるStonehenge interactive demo](docs/demo.webp)

*測定環境: RTX 5060 Ti 16 GB*

| 構成 | latency | fps | peak VRAM |
|---|---:|---:|---:|
| steps=3, cache=18, ring+preq | 72.9 ms/frame | ~13.7 | 10.37 GiB |
| steps=4, cache=18, ring+preq + online LoSA | 70.8 ms/frame | ~14.1 | 10.77 GiB |
| steps=4, cache=14, ring+preq + online LoSA | 64.8 ms/frame | ~15.4 | 9.59 GiB |
| steps=3, cache=18, ring+preq + online LoSA | 57.4 ms/frame | ~17.4 | 10.76 GiB |

いずれもquantized GEMM static、pinned upstream SageAttention、CUDA graphs、
compact int8 KV/capture、fused refiner repair pathを使います。online LoSAというのは
chunk 6からsparse attentionを有効化し、4 chunkごとにmaskをrefreshしています。
steps=3は速度/品質のスイートスポット、steps=4はreference recipeで、steps=2も推論は
可能ですが目に見える滲みが出ます。

## Quick start

前提: Linux x86-64、sm120 NVIDIA GPU、complete CUDA 12.8 toolkit
(`CUDA_HOME`をそのtoolkitに設定するか、自動検出される`$HOME/cuda-env`か
`/usr/local/cuda`に導入)、`uv`、Hugging Faceへの接続、約35 GBの空きdisk。
LingBot-World v2 weightsは非商用ライセンスであることに注意してください。

CUDA toolkit、Python環境、pinned SageAttentionビルドと必須のCUDA graph検証、
checkpointのdownloadを含む完全な手順は
[docs/INSTALL.md](docs/INSTALL.md)にあります。準備が済んでいれば:

```bash
./scripts/run_interactive_server.sh
# http://127.0.0.1:8160/ を開く
```

checkpointが別場所にある場合:

```bash
B16_CHECKPOINT_ROOT=/path/to/checkpoints ./scripts/run_interactive_server.sh
```

既定の`stonehenge` presetは圧縮済みでrepoに入っているので、右上の+マークを押して
"CREATE WORLD"をクリックすればすぐに動かせます。初回起動はkernel compileで
数分かかります。ブラウザへの画像uploadとofflineでのcustom preset作成は
[app/README.md](app/README.md)に記載しています。

## ハードウェア対応

- RTX 5060 Ti 16 GB/sm120: 実機検証済み
- RTX 5070 Ti/5080/5090など16 GB+ sm120: 動く可能性はかなり高いが未検証
- RTX 5070クラスの12 GB card: support line未満。Stonehenge peakは約10.4–10.8 GiB
  なので、server起動前の事前計算による初期画像conditioningであれば可能性はあり、
  runtime image uploadのVAE encoder memoryを含まない場合ということです。
- sm89/Ada: 非LoSAなら動く可能性が高いです。LoSAはsm120 kernel依存なので、
  そのkernelの移植が必要です。
- ROCm: unsupported。演算精度と演算量上の要件を満たせば16fpsは可能でしょうが、移植指針の記載にとどめています。
  詳細は`docs/INSTALL.md`のporting notesを参照してください。

16 fpsの目安としては、fp8/int8で
180 TFLOPS/TOPS級のtensor throughputがあること、です。

## Layout

- `engine/` — causal DiT、rolling KV cache、KV refiner、pixel decoder、
  quantized/Triton/SageAttention kernel
- `app/` — websocket demo serverとcamera-control UI
- `bench/` — profiling、品質gate、VRAM tool、再現コマンド
- `docs/` — インストール([INSTALL.md](docs/INSTALL.md))、フラグ
  ([FLAGS.md](docs/FLAGS.md))、cache不変条件([CACHE_STATE.md](docs/CACHE_STATE.md))、
  移植ノート

## Development

GPUやmodel weightsなしでも、`app/b16_app/mock_server.py`でUIとwebsocket
protocolを動かせます。CPU単体テストは`pytest`と`ruff check .`で実行できます。
[AGENTS.md](AGENTS.md)にタスク別の参照ドキュメント対応表と、エンジン作業に
適用される正しさのルール(CUDA graph検証、目視確認、flag registry)を
まとめています。

## 測定と品質

interactive launcherは`B16_PROFILE=demo-losa`を選択します。LoSAなしの検証済み
demo pathは`B16_PROFILE=demo`です。個別の`B16_*` overrideはcontrolled
experiment用です。

標準benchmark入力は圧縮済み`bench/stonehenge_preset.pt.xz`としてrepoに入って
いるので、multi-GB fixtureやvendor checkoutは不要です。fps/VRAMを報告するときは、
commit、GPU、CUDA/PyTorch/SageAttention version、effective `B16_*`、
warmup/measured chunksを一緒に記録してください。benchmark用には次のJSON reportを
使えます。

```bash
mkdir -p outputs
.venv/bin/python bench/report_config.py > outputs/b16-config-report.json
```

WASD移動と左右yawはupstream-alignedな操作です。R/Fの上下移動と上下矢印のpitchは、
Esc settingsの`extra controls`をopt-in有効化した場合だけ使えます。これらは
upstream interactive action分布外なので品質が落ちる可能性があります。keyboard
rotation速度は`B16_CAMERA_TURN_DEG`で調整できます(latent frameあたりの角度、
default `3.0`)。cf18 ring+preqは全ring位置がcompileされるだけのwarmupが必要です。
cache圧縮やLoSAなどはロスレスではなく近似なので、品質が多少損なわれている点は
注意してください。詳細な再現コマンドは[bench/README.md](bench/README.md)に
あります。

## 参考文献

- Gene Chou et al.,
  [FastFrames: Video Generation at Interactive Latency](https://arxiv.org/abs/2611.23226) —
  Apple FastFramesの論文です。
- Zelin Gao et al.,
  [Infinite Worlds with Versatile Interactions](https://arxiv.org/abs/2607.07534) —
  LingBot-World v2のtechnical reportです。
- Enhuai Liu et al.,
  [LoSA: Near-Lossless Sparse Attention for Training-Free Video Diffusion Acceleration](https://arxiv.org/abs/2608.12032) —
  b16-worldのoracle/online LoSA実装が参照したアルゴリズム論文です。
  実装詳細は[docs/FLAGS.md](docs/FLAGS.md)と
  [docs/CACHE_STATE.md](docs/CACHE_STATE.md)にあります。

## License

新規オリジナルコードはApache-2.0ですが、Apple FastFrames由来部分を含むファイルは
個別表記に従います。同梱の`.pt.xz`データ成果物はApache-2.0プロジェクトコードではありません。
`bench/stonehenge_preset.pt.xz`はLingBot由来データで、
保守的にCC BY-NC-SA 4.0扱い、`app/b16_app/presets/greatwall.pt.xz`も同じくLingBot由来例から
派生した成果物で同一条件です(条項は`NOTICE`参照。stonehengeの来歴は`bench/STONEHENGE_PRESET.md`)。
model weightsはこのrepository自体には同梱しません。LingBot-World v2 DiT weightsはCC BY-NC-SA 4.0で
非商用限定です。installでは別配布のpreconverted umT5 mirror(Apache-2.0、GoogleのumT5-XXLを
`ai-toolkit`が変換したもののrepack)と、upstream licenseのWan2.1 VAEをdownloadします。
詳細は英語READMEと`NOTICE`を参照してください。
