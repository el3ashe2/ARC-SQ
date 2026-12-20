# ARC (arc_t5r5) على Qwen3.5 — نتائج الاختبار (RTX 2070 8GB، Ubuntu، Python 3.10، torch 2.14.0+cu130)

التاريخ: 2026-12-15 — الجهاز: HP Z400، Ubuntu، RTX 2070 8GB (7.60 GiB متاح)، 4 أنوية، 32GB RAM، SATA II SSD (~236 MB/s)، Python 3.10، torch 2.14.0+cu130، transformers 5.17.0، triton 3.8.0.
ملاحظة: numba.cuda غير متاح على السيرفر (CUDA 13 بدون libnvvm)، لذلك الفك يتم بنواة **OpenAI Triton** (`arc_triton_gpu.py`) مع بديل PyTorch (`arc_torch_gpu.py`).

> **تحديث v4.1:** نُقلت الوحدات إلى حزمة `arc_sq/` (مثل `arc_sq/format.py`، `arc_sq/triton_gpu.py`، `arc_sq/torch_gpu.py`، `arc_sq/server.py`، `arc_sq/generate.py`) و`tests/qwen35_server.py`. الأسماء القديمة المذكورة في هذا السجل التاريخي ما زالت تعمل عبر shims في جذر المستودع.

## 1) Qwen3.5-9B (المكافئ لـ qwen3.5:latest على Ollama)

المصدر: Qwen/Qwen3.5-9B (bf16 safetensors، 19.3GB) — نفس أوزان Ollama الأصلية قبل تكميم Q4_K_M.

### النسخة v2 (Triton + ضغط lm_head + Q8 لـ embed_tokens) — الأحدث

| البند | v1 | **v2** | التحسّن |
|---|---|---|---|
| ملف .arc الكلي | 8596.00 MiB (9.01 GB) | **6331.09 MiB (6.64 GB)** | **-26.3%** (توفير 2.22 GiB) |
| الأوزان الخطية المضغوطة | 4685.56 MiB (358 طبقة) | **5332.23 MiB (359 طبقة، تشمل lm_head)** | — |
| أوزان خطية | 7,369.68M | **8,386.80M** | +lm_head 1,017M |
| embed_tokens | fp16 غير مضغوط (~1985 MiB) | **Q8 per-row (~994 MiB)** | -50% |
| bits/weight (خطي) | 5.333 | **5.333** | 6.00x fp32 / 3.00x fp16 |
| Weight Err% | 5.96% | **5.94%** | — |
| PPL (WikiText-2 test، 4096 توكن) | 12.193 (223.5s) | **12.305 (6.6s)** | **زمن أسرع 33.9x**، PPL +0.9% |
| زمن التحميل (fused، ذاكرة مؤقتة دافئة) | 45.3s موديل | **5.03s موديل** (create 1.37 + stream 3.33 + nonlinear 0.05) + 1.91s توكنيزر = **6.93s جاهز** | **9x أسرع** |
| زمن التحميل (قرص بارد) | ~45s | ~22-25s | محدود بسرعة القرص (~236 MB/s) |
| VRAM | ~5100 MiB (embed+lm_head على CPU) | **6636 MiB** (embed Q8 على GPU) / **5666 MiB** مع `--embed-cpu` | — |
| زمن الحزم | 547.1s | 584.4s | — |

ملاحظات v2:
- `lm_head` (248320×4096 = 1.017B وزن) مضغوط بـ arc_t5r5 كباقي الطبقات، ويُفك على شرائح 8192 صف (`ChunkedArcLinear`) لحساب logits بدون تخصيص 2GB fp16.
- `embed_tokens` مخزّن Q8 (int8 + scale fp32 لكل صف) ويُجمع ويفك على الطاير (`Q8Embedding`).
- PPL يُحسب بأسلوب HF (logsumexp على شرائح lm_head) بدون تخزين logits كاملة.
- VRAM 6636 MiB من 7786 MiB متاح → الهامش ~1.1 GiB فقط؛ يجب إنزال نماذج Ollama (`keep_alive:0`) قبل تحميل 9B v2، أو استخدام `--embed-cpu` (VRAM 5666 MiB، نفس PPL 12.305).
- PPL v2 (12.305) مقابل v1 (12.193): فرق +0.9% بسبب ضغط lm_head بـ 5.33 بت/وزن (وQ8 للـ embed شبه بلا فقد).

### الأجوبة (إنجليزي، greedy، 80 توكن، بدون thinking) — v2

**Q1: What is the capital of Egypt and name two famous landmarks there?**
- ARC: The capital of Egypt is **Cairo**. ... 1. **The Pyramids of Giza** ... (Great Pyramid of Khufu, Giza Necropolis) ...
- Ollama: The capital of Egypt is **Cairo**. ... 1. **The Pyramids of Giza** ...

**Q2: Write a Python one-liner to check if a string is a palindrome.**
- ARC: `print(all(c == s[-1-i] for i, c in enumerate(s)))` + شرح (case-sensitive، بدون تجاهل المسافات)
- Ollama: `print(all(c == s[-i-1] for i, c in enumerate(s)))  # Returns True if s is a palindrome, False otherwise`

**Q3: Explain in two sentences why the sky is blue.**
- ARC: The sky appears blue because Earth's atmosphere scatters shorter wavelengths of sunlight, such as blue and violet, more effectively than longer wavelengths like red. Although violet light is scattered even more than blue, our eyes are more sensitive to blue light, and some violet light is absorbed by the upper atmosphere...
- Ollama: The sky appears blue because Earth's atmosphere scatters shorter wavelengths of sunlight, such as blue and violet, more effectively than longer wavelengths like red or yellow. This phenomenon, known as Rayleigh scattering...

### النسخة v1 (أرشيف)

| البند | القيمة |
|---|---|
| ملف .arc الكلي | 8596.00 MiB (9.01 GB) |
| الأوزان الخطية المضغوطة | 4685.56 MiB (358 طبقة، 7,369.68M وزن) |
| Weight Err% | 5.96% |
| PPL | 12.193 (223.5s) |
| التحميل | 45.3s موديل (create 3.3s + stream 20.9s + nonlinear 21.1s) + 2.1s توكنيزر |
| VRAM | ~5100 MiB (embed fp16 + lm_head fp32 على CPU) |

ملاحظة: الأصل fp16 لـ 9B يحتاج ~19.3GB VRAM ولا يدخل في كارت 8GB، لذلك PPL الأصل لم تُحسب على السيرفر؛ المرجع للمقارنة هو Ollama qwen3.5:latest (Q4_K_M).

## 2) Qwen3.5-0.8B (تحقق كامل: الأصل مقابل ARC على نفس السيرفر)

| Method | Weight Err% | PPL | Packed | Bits/w | Ratio | Load (model) | VRAM |
|---|---|---|---|---|---|---|---|
| Original (FP16) | — | 25.009 | — | 32 | 1.00x | 2.1s | 1996 MiB |
| arc_t5r5 v1 (fused) | 6.13% | 25.970 (+3.84%) | 378.41 MiB | 5.334 | 6.00x | 0.97s | 1290 MiB |
| **arc_t5r5 v2** (Triton + lm_head + Q8 embed) | **5.99%** | **26.232 (+4.89%)** | 540.07 MiB* | 5.334 | 6.00x | **1.60s** | **1054 MiB** |

ملف v2: `qwen3.5-0.8b-v2.arc` (807.81 MiB total مقابل 889.37 MiB في v1)، 237 طبقة، 849.41M وزن، حزم 48.3s.
\* 540.07 MiB خطي (يشمل lm_head) + ~248 MiB embed Q8. PPL v2 ارتفع قليلاً عن v1 (26.232 مقابل 25.970) لكن الحجم أصغر والـ VRAM أقل. الأجوبة الثلاثة سليمة ومطابقة للمعنى.

## 3) التحسينات الهندسية المنفذة في v2

1. **نواة Triton للفك** (`arc_triton_gpu.py`): بلاطات BO=32/BI=64، فك مباشر إلى fp16 داخل scratchpad مشترك، مع دعم بداية صف `o0` (لفك lm_head شرائح).
   - قياس: 0.8ms مقابل 17.3ms لبديل PyTorch (20.7x) لطبقة 12288×4096؛ أقصى فرق ~6e-5 (تقريب fp16).
   - إصلاح تجاوز int32 في حساب `bit = j*15` لطبقة lm_head (248320×4096 → 5.09e9 بت > 2^31) بترقية الفهرس إلى int64.
   - حشوة 128 بايت بعد منطقة الـstream لأن النواة تقرأ 4 بايت لكل متجه وقد تتجاوز نهاية آخر stream.
2. **ضغط lm_head** (`--compress-lm-head`): ضمن الطبقات الخطية في الملف، `ChunkedArcLinear` يفك 8192 صفاً في المرة ويراكم `F.linear`؛ PPL يحسب logsumexp على شرائح.
3. **Q8 لـ embed_tokens** (`--quant-embed`): int8 متماثل لكل صف + scale fp32؛ `Q8Embedding` يجمع الصفوف ويفكها على الطاير؛ يدعم `--embed-cpu` (مخزون على RAM، يُنقل الصف المطلوب فقط إلى GPU).
4. **تسريع التحميل**: استبدال embed_tokens المؤقت بـ Identity قبل `to_empty` يمنع تخصيص 2GB fp16 وهمية (create: 5.69s → 1.37s)؛ مضاعفة مخزن القراءة إلى 64MB مع ذاكرة مثبتة ومزدوجة.
5. إصلاح حلقة حساب Weight Err% للطبقات الكبيرة (فك على شرائح + `empty_cache` لكل طبقة) بعد OOM عند lm_head.

## 4) تسريع التوليد (Decode): Fused Triton GEMV + FLA + CUDA Graphs

القياس: greedy، نفس البرومبت (23 توكن)، RTX 2070 8GB.

### 4.1 أرقام tok/s (decode، 32 توكن إلا ما ذُكر)

| المرحلة | 0.8B v2 | 9B v2 |
|---|---|---|
| eager baseline (unpack tile + cuBLAS) | 7.90 | 5.38 |
| + Fused Triton GEMV (vec) | 7.91 | 5.76 |
| + flash-linear-attention 0.6.1 | 9.20 | 6.69 |
| **+ CUDA Graph + StaticCache (`arc_fastgen.graph_generate`)** | **63.4 tok/s** (call1، 64 tok) / 49.3 (call0 مع الرسم) | **13.1 tok/s** (call1، 64 tok) / 12.6 (call0 مع الرسم) |

- 0.8B graph: 64 توكن إجمالاً 0.80s في النداء الثاني (VRAM 1104 MiB)، والنداء الأول 3.72s (يشمل ~2s ترجمة/رسم).
- 9B graph: 64 توكن إجمالاً 5.16s (VRAM 6772 MiB)، النداء الأول 8.14s.
- تحقق الدقة: `verify_fastgen.py` يقارن مخرجات CUDA Graph مع `model.generate` eager → **تطابق توكن-بتوكن True** على 0.8B و 9B (24 توكن).

### 4.2 تفاصيل التنفيذ

- **نواة `_arc_fused_gemv_kernel` (مستوى العناصر)**: لكل عمود إخراج، حلقة على K_in بخطوة BLOCK_K (وزن واحد لكل خطوة)، تجميع fp32، كتابة `y_out` مرة واحدة بدون atomic. تُستخدم لشرائح lm_head (ChunkedArcLinear عند M==1).
- **نواة `_arc_fused_gemv_vec_kernel` (مستوى المتجهات — الافتراضية)**: الفكرة أن كل 3 أوزان متتالية في اتجاه الصفوف تشترك في نفس المتجه/الكود (arc+theta+r). تُقسَّم الأعمدة إلى 3 أصناف phase (p=0,1,2) وكل صنف يمر على متجهاته فقط (خطوة 3)؛ النافذة `o_base = 3*T0 - p + 3*t` والفهرس `j = (i*out_dim - p)//3 + T0 + t`. النتيجة تُكتب في 3 نوافذ fp32 (`part`) ثم `_arc_reduce3_kernel` يجمعها إلى fp16؛ وإذا كان out_dim يقبل القسمة على 3 (MOD3) تُكتب fp16 مباشرة بمرور واحد.
  - جدول الاتجاهات مخزّن كمصفوفة مسطّحة fp16×3 محزومة في uint64 (`dirs64`، 8 بايت/اتجاه) ويُفك بالـ bitcast داخل النواة، بدلاً من gather من جدول 2D (تشخيص: إزالة gather الاتجاهات خفّضت 956→477µs، وإزالة gather الاتجاهات+rmax → 398µs؛ لذا الحزم في uint64 كان الأسرع).
  - `val = d * (ri * 0.03225806451612903 * rmax)` (ضرب بمقلوب 31 بدل `tl.div_rn`).
  - الإعداد المضبوط: `VEC_CFG = (BLOCK_V=64, BLOCK_K=64, num_warps=8)` → 84–89 مليار وزن/ثانية للطبقات (lm_head ~125 G/s، ~8.2ms).
  - دقة النواة: max_abs 0.00195–0.00391، rel ≤ 0.00094.
  - ملاحظة: التصميم المطلوب بـ dir_x/dir_y/dir_z مسطحة (مصفوفة 3×1024) كان أبطأ لأن عنق الزجاجة كان gather الاتجاهات لكل عنصر؛ التصميم المتجهي يقلل عدد الـ gathers إلى 1/3 ويقرأ كل كود مرة واحدة لكل 3 قنوات.
- **التوزيع**: M==1 (أو M≤4) → النواة المدمجة؛ prefill M≥16 → scratchpad + cuBLAS كما هو (لم يتغير).
- **flash-linear-attention 0.6.1** مثبتة بـ `pip install --user` (تُسرّع GatedDeltaNet). **`causal-conv1d` فشل بناؤها على السيرفر** (خطأ compile) فتبقى transformers تستخدم بديل PyTorch المرجعي (تحذير فقط).
- **CUDA Graph** (`arc_fastgen.py` → `graph_generate`): prefill عادي + 1–2 خطوة decode eager للتهيئة، ثم `torch.cuda.CUDAGraph` يلتقط `model(...)` + argmax مع `StaticCache`، ثم replay حلقة. greedy فقط.
  - يتطلب أن تكون `embed_tokens` (Q8Embedding) على GPU؛ إذا كانت على CPU يفشل الرسم (نسخ H2D أثناء capture) ويرجع تلقائياً إلى `model.generate`.
  - **إصلاح مهم**: Qwen3.5 يخزّن `rope_deltas` بعد أول `generate`؛ وعند وجوده يبني forward مسار decode `position_ids` بـ `torch.arange` على CPU ثم `.to(cuda)` وهو نسخ H2D غير مسموح داخل CUDA Graph (`cudaErrorStreamCaptureInvalidated`). الحل في `graph_generate`: تصفير `rope_deltas = None` قبل prefill (للنص فقط القيمة أصفار فالنتيجة مطابقة). هذا كان سبب فشل الرسم بعد أي `generate` سابق (ظهر كـ eager_fallback في verify).
- **torch.compile**: لا فائدة (9.20→7.88 tok/s) — حُذف من المسار.

## 5) كسر حاجز 18–20 tok/s: نواة split-K + جداول صغيرة + أكواد 16-بت (v3)

القياس: greedy، 64 توكن، `bench_fastgen.py` (call1 decode tok/s / إجمالي الزمن).

### 5.1 أرقام tok/s

| المرحلة | 0.8B | 9B |
|---|---|---|
| graph قبل (v2، النواة المتجهاتية القديمة 3 مراحل + reduce3) | 63.4 / 0.80s | 13.1 / 5.16s |
| + نواة split-K + جدولا phi/theta (ملفات v2، 15-بت) | 84.65 / 0.71s | 19.32 / 3.70s |
| **+ أكواد 16-بت (`--codes16`، v3) + مخزن part fp16** | **89.91 / 0.69s** | **29.89 / 2.55s** |

- call0 (يشمل الرسم/الترجمة): 0.8B 67.30 tok/s، 9B 27.35 tok/s.
- VRAM: 0.8B v3 1136 MiB؛ 9B v3 6904 MiB جاهز / ~7104 بعد التوليد (v2: 6772).
- تحميل 9B v3: 7.45s موديل فقط / 9.76s جاهز.
- التحقق: `verify_fastgen.py` → تطابق توكن-بتوكن True على 0.8B و9B v3. `test_newkernel.py` (النواة الجديدة مقابل unpack + F.linear على طبقات حقيقية من الأصناف mod3=0/1/2): max_abs 0.0010–0.0020، rel 0.00032–0.00059.
- PPL v3 = v2: 0.8B **26.232** (v2 26.232)، 9B **12.306** (v2 12.305)، Weight Err% 5.99% / 5.94% (مطابق لـ v2). الأكواد 15-بت نفسها مخزّنة فقط كـ uint16، فلا فقد إضافي.

### 5.2 ما الذي تغيّر

1. **نواة المتجهات split-K `_arc_fused_gemv_splitk_kernel`** (بديل `_arc_fused_gemv_vec_kernel` القديمة):
   - كل بلوك يعالج `BLOCK_T` ثلاثيات أعمدة (3 أعمدة تشترك في الكود نفسه)، ويمر على شريحة صفوف بخطوة `stride` ويجمع 3 سجلات fp32 (مساهمات الاتجاه x/y/z) **بدون `tl.sum` داخل الحلقة** → ضغط سجلات أقل وحلقة نظيفة.
   - فهرس بدون قسمة: `j = i*o3 + (c0 + bcoef*s) + T0 + t` حيث `out_dim = 3*o3 + MOD3`؛ ثوابت لكل MOD3 (0: r0=0,stride=1,bcoef=0؛ 1: r0=p,stride=3,bcoef=1؛ 2: r0=(2p)%3,stride=3,bcoef=2).
   - الشبكة `(n_win, n_phase, split)`؛ `split` تُخطَّط تلقائياً لملء الـGPU: `base=n_win*n_phase`، `split=ceil(target/base)` بسقف 128 و`s_max//16`.
   - **`DIRECT`**: عندما MOD3==0 و split==1 → كتابة fp16 مباشرة بمرور واحد بلا أي finalize (42% من أوزان 9B).
   - غير ذلك: تُكتب 3 مساهمات في مستويات `part` بنوع **fp16** (بدل fp32 سابقاً → نصف الذاكرة/النطاق).
2. **`_arc_finalize_kernel` خفيفة** (بديل `_arc_reduce3_kernel`): تجمع `nplanes` مستوى fp16 إلى fp16؛ ~12.9µs/استدعاء، 12.83ms لكل 4 خطوات (~3.2ms/توكن على 249 استدعاء)، ولا تُستدعى أصلاً لطبقات MOD3==0 و split==1.
3. **جدولان صغيران بدل جدول 1024 اتجاه**: `phi32` (sphi,cphi) و`th32` (cosθ,sinθ) — 32 مدخل fp16×2 محزوم في uint32 لكل منهما، والاتجاه يُعاد بناؤه `(cosθ·sphi, sinθ·sphi, cphi)`. مشتق من `DIR_TABLE` نفسه (أقصى خطأ 0.00026). التشخيص أثبت أن gather الاتجاهات كان ~50% من زمن النواة؛ تقليصه من 1024 إلى 32 مدخل (يبقى في L1) أعطى 1.5–2.3x.
4. **`--codes16` (صيغة v3)**: كل كود 15-بت يُخزَّن uint16 (تحميل 16-بت واحد بدل 4 بايتات + إزاحات)؛ الحجم +6.25% فقط، وأكبر مكسب منفرد (9B: 19.3 → 29.9). الترويسة تحمل `"code_bits"` لكل طبقة، وكل مسارات الفك (`fused_gemv_vec`، `fused_gemv`، `unpack_into_f16*`، `ChunkedArcLinear`، `load_arc`/`load_arc_fused`) تقرؤه.
5. **الإعداد**: `VEC_CFG = VEC_CFG_BIG = (BLOCK_T=256, num_warps=2, target_blocks=1440)` — نفس الإعداد للطبقات الصغيرة والكبيرة (المسح داخل النموذج: num_warps=2 أفضل من 4/8 مع النواة الجديدة).

### 5.3 أين ذهب الزمن الآن (9B v3، 4 خطوات decode، profiler)

| النواة | الزمن / 4 خطوات | لكل خطوة |
|---|---|---|
| `_arc_fused_gemv_splitk_kernel` | 84.96 ms | ~21.2 ms |
| `_arc_finalize_kernel` (996 استدعاء) | 12.83 ms | ~3.2 ms |
| إجمالي CUDA | — | 31.97 ms |
| lm_head (248320×4096، mod3=1) | — | **3.09 ms** (كان 10.61 ms) |

### 5.4 ملاحظتان على التصميم المقترح (انحراف متعمّد)

- **MOD3 Padding لـ lm_head لم يُنفَّذ** (لم نُعِد حزم lm_head بحشو صفّين إلى 248322): النواة الجديدة تخدم MOD3≠0 بسرعة قريبة جداً. قياس نواة فقط (u16 + جداول صغيرة، BLOCK_T=512):

| الشكل | mod3 | جديد | قديم |
|---|---|---|---|
| 4096×12288 | 1 | 0.258 ms (195 G/s) | 0.56 ms |
| 12288×4096 | 0 | 0.207 ms (243 G/s) | 0.56 ms |
| 8192×4096 | 2 | 0.140 ms (240 G/s) | 0.37 ms |
| 248320×4096 | 1 | **2.963 ms** (343 G/s) | 10.5 ms |
| 248322×4096 (حشو) | 0 | 2.649 ms (384 G/s) | 7.8 ms |

  فرق الحشو 0.31ms فقط (10%) ولا يستحق إعادة حزم 6.6GB؛ والقياس الفعلي داخل النموذج lm_head = 3.09ms/خطوة.
- **الجمع داخل البلوك بـ shared memory لم يُستخدم**: النواة تجمع 3 القنوات في سجلات fp32 أصلاً، والتوازي الإضافي جاء من split-K؛ و`_arc_reduce3_kernel` أُلغيت واستُبدلت بـ `_arc_finalize_kernel` على fp16 (12.9µs/نداء) مع مسار DIRECT للطبقات mod3=0.

### 5.5 حجم الملفات والحزم

| الملف | v2 | v3 (`--codes16`) | الفرق |
|---|---|---|---|
| `qwen3.5-0.8b-v3.arc` | 807.81 MiB (مضغوط 540.07) | **841.56 MiB** (مضغوط 573.82) | +4.2% |
| `qwen3.5-9b-v3.arc` | 6331.09 MiB (مضغوط 5332.23) | **6664.36 MiB** (مضغوط 5665.49) | +5.3% (المضغوط +6.25%) |

- زمن حزم 9B v3: 544.5s إجمالاً (481.4s للطبقات الـ359).

## 6) إعادة قياس v3 مع Triton cache دافئ + سبب بطء PPL + خادم OpenAI

### 6.1 النتيجة المختصرة

- **سبب PPL 32.1s في تقرير v3**: ليس مسار بايثون بطيئاً؛ مسار prefill لـ`codes16` يستخدم نواة Triton `_arc_unpack_tile_kernel` (U16=True) فعلاً. الزمن الزائد كان **ترجمة Triton الباردة** لـتخصيصات (specializations) جديدة عند أول prefill/PPL، وأضاف ~28s لـ9B و~13s لـ0.8B في القياس الأول فقط.
- بعد تسخين prefill (نافذة واحدة) + إعادة القياس: PPL متطابق تماماً، و**v3 أسرع من v2 في prefill**:

| القياس (Triton دافئ) | 0.8B v3 | 0.8B v2 | 9B v3 | 9B v2 |
|---|---|---|---|---|
| PPL (4096 توكن) | 26.232093 | 26.232093 | 12.306263 | 12.306263 |
| زمن PPL بعد التسخين | **1.26–1.30s** | 1.24s | **4.43–4.44s** | 4.71–4.72s |
| تحميل جاهز (صفحات الملف دافئة) | 2.43s | — | **4.98s** | 5.06s |
| تحميل جاهز (صفحة القرص باردة) | 4.81s | 9.74s* | 25.71s | 24.42s |
| VRAM بعد التحميل | 1290 MiB | 1054 MiB | 6904 MiB | 6572 MiB |

\* v2 0.8B قراءة أولى بعد تشغيل `instantiate` بطيء؛ v3 وصل 4.81s ثم 2.43s في تشغيل ثانٍ. تفاصيل 9B: `comp_stream` 14.75s بارد → 2.40s دافئ، `create` 3.22s → 0.48s، tokenizer 2.18s → 1.71s.
- **الإصلاح المطبق**:
  1. `arc_triton_gpu.TritonArcUnpacker.warmup` يخصص مخزن stream كافياً لـ16-بت ويسخّن `code_bits=15` و`16` (كان يخصص 1024 بايت فقط وقد يسبب OOB لـ16-بت).
  2. `test_qwen35_server.py` يمرّ بنافذة PPL واحدة غير محسوبة (`ppl_warmup_s`) قبل قياس `ppl_arc_s`، فلا تدخل ترجمة Triton في الزمن المنشور.
  3. `arc_server.py` يسخّن مسار prefill (كل طبقات language model + شرائح lm_head) ومسار decode (CUDA Graph) عند الإقلاع.
- التقارير: `report_0.8b_v3_warm.json` و`report_9b_v3_warm.json`.

### 6.2 خادم OpenAI-compatible (`arc_server.py`)

- نقاط النهاية: `GET /health`، `GET /v1/models`، `POST /v1/chat/completions`، `POST /v1/completions`.
- يدعم `stream: true` ببث SSE لحظي (توكن-توكن) مع `stream_options.include_usage`، و`stream: false` عادي، وقرار greedy (temperature/penalties غير مطبقة حالياً).
- التوليد عبر `arc_fastgen.graph_generate_stream` (CUDA Graph + StaticCache + Fused GEMV) مع `GEN_LOCK` لطلب واحد في كل مرة.
- **قياس الخادم فعلياً على السيرفر**:
  - 0.8B v3 (منفذ 8091): تحميل 7.38s + تسخين prefill 2.53s + تسخين decode 1.10s؛ أول chunk 0.555s؛ 31 توكن في 0.829s (~114 tok/s)؛ Cairo في 0.557s.
  - 9B v3 (منفذ 8092): تحميل 15.70s + تسخين prefill 2.60s + تسخين decode 1.47s؛ أول chunk 0.777s؛ 48 توكن في 2.194s (~33.3 tok/s)؛ Cairo (non-stream) في 0.686s؛ VRAM ~6904 MiB وقت التشغيل.
- التشغيل:
  ```bash
  cd /home/pc/arc_test
  python3 -u arc_server.py --arc qwen3.5-9b-v3.arc --host 127.0.0.1 --port 8092 --max-new-tokens 128
  # للوصول من Open WebUI/VS Code على الشبكة: --host 0.0.0.0 (على مسؤوليتك) أو SSH tunnel
  curl -N http://127.0.0.1:8092/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"model":"qwen3.5-9b-v3","stream":true,"messages":[{"role":"user","content":"Hi"}]}'
  ```
- ملاحظة تشغيل 9B: يجب إيقاف/إنزال نماذج Ollama (`keep_alive:0`) قبل تشغيل الخادم لتفريغ VRAM؛ الخادم الحالي يعمل على `127.0.0.1:8092`.

## الملفات

- على السيرفر `/home/pc/arc_test/`: 
  - `qwen3.5-9b.arc` (9.01GB)، `qwen3.5-9b-v2.arc` (6.64GB)، `qwen3.5-9b-v3.arc` (6.98GB)، `qwen3.5-0.8b.arc` (889MiB)، `qwen3.5-0.8b-v2.arc` (808MiB)، `qwen3.5-0.8b-v3.arc` (841.56MiB)
  - `report_9b.json`، `report_9b_v2.json`، `report_9b_v2_embedcpu.json`، `report_9b_v3.json`، `report_0.8b.json`، `report_0.8b_v2.json`، `report_0.8b_v3.json`
  - `logs/test_9b_v2.log`، `logs/test_9b_v2_embedcpu.log`، `logs/test_0.8b_v2.log`، `logs/ppl_v3.log`، `logs/ppl_9b_v3.log`، `logs/final_v3.log`، `logs/pack_9b_v3.log`
  - `models/Qwen3.5-9B/` (19.3GB)، `models/Qwen3.5-0.8B/` (1.75GB)
  - الكود: `arc_fast.py`، `arc_fast_gpu.py`، `arc_fused_gpu.py`، `arc_torch_gpu.py`، `arc_triton_gpu.py`، `arc_format.py`، `test_qwen35_server.py`
- محلياً `H:/NewEquation/`: نفس ملفات الكود + `test_qwen35_server.py` + تقارير JSON + `_remote.py`

## تشغيل اختبار لاحق

```bash
# 9B v2 (يجب إنزال نماذج Ollama أولاً لتفريغ VRAM)
curl -s http://127.0.0.1:11434/api/generate -d '{"model":"qwen3.5:latest","keep_alive":0}' >/dev/null
cd /home/pc/arc_test
python3 test_qwen35_server.py --model models/Qwen3.5-9B --arc qwen3.5-9b-v2.arc \
  --skip-pack --skip-orig --compress-lm-head --quant-embed \
  --ollama-model qwen3.5:latest --max-new 80 --report report_9b_v2.json
# لو VRAM ضيق أضف: --embed-cpu
```

```bash
# حزم نسخة v2 من الصفر
python3 arc_format.py pack --model models/Qwen3.5-9B --out qwen3.5-9b-v2.arc \
  --local-files-only --compress-lm-head --quant-embed
# حزم نسخة v3 (أكواد 16-بت، الأسرع)
python3 arc_format.py pack --model models/Qwen3.5-9B --out qwen3.5-9b-v3.arc \
  --local-files-only --compress-lm-head --quant-embed --codes16
# اختبار v3 (PPL + أجوبة)
python3 test_qwen35_server.py --model models/Qwen3.5-9B --arc qwen3.5-9b-v3.arc \
  --skip-pack --skip-orig --skip-ollama --compress-lm-head --quant-embed --report report_9b_v3.json
```


## ARC v4 (16-bit pure precision: 5 arc + 5 theta + 6 R)

- ضغط 16-bit صاف (r_bits=6) داخل نفس كلمة 16-bit: bits/weight ~5.667 (نفس الحجم تقريباً)، دقة R 64 مستوى بدل 32.
- 0.8B: Weight Err 5.78% | PPL (4096 tok) 26.001 | VRAM 1070 MiB | size 841.57 MiB
- 9B: Weight Err 5.74% | PPL (4096 tok) 12.395 | VRAM 6968 MiB | size 6664.36 MiB


## 6) Qwen1.5-MoE-A2.7B-Chat — ARC v4-MoE (5+5+6 بت)

القياس: RTX 2070 8GB، 4096 توكن PPL، greedy 24 توكن.

| البند | القيمة |
|---|---|
| حجم ملف `.arc` | 9,939,272,911 بايت (9.26 GiB) — تيارات Zstd 9,608,926,491 (توفير 3.0%) |
| البنية | 193 طبقة، 48 معامل خبير (2,880 مصفوفة خبير)، 14.00B وزن مضغوط (منها 12.46B خبراء) |
| Weight Err% | **5.69%** (خطي 5.76%، خبراء 5.68%) |
| PPL | **13.605** |
| VRAM | **2,268 MiB (2.22 GiB)** — الخبراء تبقى في RAM (~9.98 GiB) وتُجلب بـ Direct Top-K |
| سرعة التوليد | ~1.70–1.76 tok/s (M=1، 24 توكن) |
| زمن الحزم | 832.1s (76.6 خطي + 577.4 خبراء + 103.3 Zstd) |
| زمن التحميل | 58.6s (منها 55.3s تيارات الخبراء إلى CPU) |

- التصميم: مصفوفات الخبراء ثلاثية الأبعاد (`gate_up_proj` / `down_proj`) تُضغط ARC v4 لكل خبير بفهرسة (Layer_ID, Expert_ID)، وتُخزَّن على القرص كتيارات Zstd؛ عند التشغيل تُحمَّل للذاكرة وتُفك فقط للخبراء المختارين (Top-K) لكل توكن، لذا VRAM منخفض جداً.
- قياس الإنتروبيا (`entropy_measure.py`): 514.79M كود، H = **6.96 بت/كود = 2.32 بت/وزن** مقابل 16 بت/كود حالياً → توفير نظري 56.5% (حد شانون للتوزيع الحالي).

## 7) SDXL-Turbo UNet — ARC v4 للانتشار (743 طبقة)

| البند | القيمة |
|---|---|
| الطبقات المضغوطة | 743 (كل Linear في الـUNet) |
| Weight Err% | **5.67%** |
| VRAM | **4,406 MiB (4.30 GiB)** مقابل ~6.90 GiB للأصل |
| PSNR | **22.75 dB** |
| SSIM | **0.872** |
| زمن التوليد (4 خطوات، صورة 512) | 28.7s |
| زمن الضغط | 145.3s |
| زمن التحميل | 3.95s |

- الصور: `assets/orig_img.png` (الأصل FP16) مقابل `assets/arc_v4_img.png` (ARC v4).
