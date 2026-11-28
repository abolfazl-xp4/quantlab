<p align="center">
  <img src="docs/images/banner.svg" alt="QuantLab" width="100%">
</p>

<p align="center">
  <a href="README.md">English</a> · <b>فارسی</b>
</p>

<div dir="rtl">

# QuantLab

**QuantLab** یک اپ وب سبک است که بدون نیاز به خط فرمان، مدل‌های زبانی متن‌باز را **کوانتایز** می‌کند تا با حافظه
بسیار کمتری اجرا شوند. مدل را انتخاب کنید (ریپوی Hugging Face، پوشه محلی یا فایل `.gguf`)، روش را مشخص کنید و
دکمه را بزنید.

<p align="center">
  <img src="docs/images/ui-mockup.png" alt="رابط QuantLab (تصویر نمونه)" width="85%">
</p>

## قابلیت‌ها

- **سه روش کوانتایز:**
  - **GGUF** با llama.cpp، از `Q2_K` تا `Q8_0`، چند نوع هم‌زمان، پشتیبانی از imatrix؛ سازگار با Ollama و LM Studio
  - **BitsAndBytes** با NF4 / FP4 / INT8 (نیازمند GPU انویدیا)
  - **GPTQ** با GPTQModel و امکان استفاده از متن کالیبراسیون دلخواه (مثلاً متن فارسی)
- **ورودی‌های مختلف:** Repo ID هاگینگ‌فیس (با توکن برای مدل‌های gated)، پوشه محلی، یا فایل `.gguf`
- **تخمین حجم** خروجی پیش از شروع
- **لاگ زنده** هنگام اجرا
- **تست مدل** (چت) داخل رابط
- **آپلود مستقیم** به Hugging Face Hub
- ایمیج Docker و دستور `quantlab`

> رابط کاربری برنامه فعلاً انگلیسی است.

<p align="center">
  <img src="docs/images/size-comparison.png" alt="حجم تخمینی مدل ۷ میلیارد پارامتری" width="75%">
</p>

## نصب سریع

پیش‌نیازها: Python 3.10+؛ برای GGUF: `git` و `cmake` و کامپایلر C++؛ برای BitsAndBytes/GPTQ: GPU انویدیا با CUDA.

</div>

```bash
git clone https://github.com/abolfazl-xp4/quantlab.git
cd quantlab
python -m venv .venv && source .venv/bin/activate   # ویندوز: .venv\Scripts\activate

pip install -e .                 # هسته + GGUF
# pip install -e ".[bnb]"        # + BitsAndBytes
# pip install -e ".[gptq]"       # + GPTQ
# pip install -e ".[all]"        # همه‌چیز

bash scripts/setup_llamacpp.sh   # ساخت llama.cpp (فقط برای GGUF؛ با GPU: CUDA=ON ...)
quantlab                         # http://127.0.0.1:7860
```

<div dir="rtl">

## کدام روش را انتخاب کنم؟

| نیاز | روش |
|---|---|
| اجرا روی CPU / Ollama / LM Studio | **GGUF** با `Q4_K_M` (پیش‌فرض) |
| کیفیت بالاتر با حجم کم | GGUF با `Q5_K_M` یا `Q6_K` |
| فاین‌تیون QLoRA یا بارگذاری با transformers | **BitsAndBytes** NF4 |
| استنتاج سریع روی GPU (مثلاً با vLLM) | **GPTQ** 4-bit |

## تنظیمات

| متغیر محیطی | پیش‌فرض | کاربرد |
|---|---|---|
| `QUANTLAB_HOME` | `./workspace` | محل مدل‌های دانلودشده و خروجی‌ها |
| `LLAMA_CPP_DIR` | `./llama.cpp` | مسیر llama.cpp |

## توسعه و مشارکت

```bash
pip install -e ".[dev]"
pytest -q && ruff check .
```

راهنمای کامل در [CONTRIBUTING.md](CONTRIBUTING.md) است. هر کمکی (باگ، ایده، مستندات، بک‌اند جدید) خوش‌آمد است.

## نکات

- حافظه لازم برای کوانتایز تقریباً به اندازه خود مدل (۱۶ بیتی) است.
- تبدیل GGUF فقط معماری‌های پشتیبانی‌شده توسط llama.cpp را می‌پذیرد.
- کوانتایز همیشه کمی از کیفیت کم می‌کند؛ نتیجه را با پرامپت‌های خودتان بسنجید.
- تصویر رابط یک نمونه (mockup) است و اعداد حجم، تخمینی‌اند.

## مجوز

[MIT](LICENSE)

</div>
