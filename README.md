<div align="center">
  <img src="assets/banner.png" alt="Anka Silicon Dynamics Banner" width="100%" />
  <br/>
  <img src="assets/logo.png" alt="Anka Silicon Dynamics Logo" width="150"/>
</div>

# 🦅 Anka Silicon Dynamics: Silikon Temelli Zeka Simülasyonu

**"Donanımı Beklemiyoruz, Donanım Geldiğinde Üzerinde Koşacak Aklı İnşa Ediyoruz."**

![Anka Silicon Dynamics Status](https://img.shields.io/badge/Status-Active_Development-success?style=for-the-badge&logo=github) ![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python) ![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge) ![AI Sovereignty](https://img.shields.io/badge/AI-Sovereignty-red?style=for-the-badge)

ANKA-LLM; Türkiye'nin teknolojik tam bağımsızlık yolculuğunda, kendi GPU'sunu ve milli yapay zeka işlemcisini (NPU) üreteceği güne kadar geçen süreyi pasif bir bekleyişle değil, aktif ve stratejik bir hazırlıkla değerlendirme projesidir. Bu proje, eldeki kısıtlı donanım kaynaklarıyla, dünya devi teknoloji şirketlerinin milyar dolarlık altyapılarına karşı **"Asimetrik Üstünlük"** sağlama doktrininin yazılım cephesindeki somut karşılığıdır. Biz, donanım bariyerlerini zeka ve verimlilikle aşmayı hedefleyen bir "Yazılım Gerillası" hareketiyiz.

---

## 🏔️ Stratejik Vizyon ve Felsefe

Türkiye’nin "Büyük Hazırlık" planı, sadece bir yazılım geliştirme süreci değil, aynı zamanda dijital egemenliğimizi tesis etme mücadelesidir. Asimetrik üstünlük stratejimiz, rakibin gücünü (devasa donanımlar) kendi verimsizliklerine dönüştürürken, bizim çevikliğimizi ve odaklanmış veri stratejimizi (distillation) en büyük silahımız haline getirmektedir.

Bu vizyonun derinlemesine analizi ve stratejik yol haritası için:
👉 **[VISION.md](VISION.md)**

---

## 🚀 Hızlı Başlangıç (Quick Start)

ANKA-LLM altyapısını yerel ortamınızda denemek, milli yapay zeka ekosistemine ilk adımı atmak demektir. Aşağıdaki adımlar, projenin temel bileşenlerini bilgisayarınızda kurmanızı ve çalıştırmanızı sağlar.

### Gereksinimler
Projenin sorunsuz çalışabilmesi için modern bir geliştirme ortamı gereklidir:
*   **Python 3.10 veya üzeri:** En güncel dil özelliklerinden ve kütüphane optimizasyonlarından faydalanmak için.
*   **CUDA Destekli GPU (Opsiyonel ama Önerilen):** Eğitim simülasyonları ve model çıkarımı (inference) süreçlerinde yüksek performans almak için NVIDIA GPU önerilir, ancak CPU üzerinde de temel testler gerçekleştirilebilir.
*   **16GB+ RAM:** Veri işleme ve model yükleme süreçleri için tavsiye edilir.

### Kurulum Adımları

1.  **Repoyu Klonlayın:**
    Kaynak kodlarını yerel makinenize indirin ve proje dizinine geçiş yapın:
    ```bash
    git clone https://github.com/bahattinyunus/ANKA-LLM.git
    cd ANKA-LLM
    ```

2.  **Sanal Ortam Oluşturun (Şiddetle Önerilen):**
    Bağımlılıkların sistem genelindeki diğer Python projeleriyle çakışmaması için izole bir sanal ortam oluşturun:
    ```bash
    python -m venv venv
    # Windows kullanıcıları için aktivasyon:
    .\venv\Scripts\activate
    # Linux ve MacOS kullanıcıları için aktivasyon:
    source venv/bin/activate
    ```

3.  **Kritik Bağımlılıkları Yükleyin:**
    Projenin çalışması için gerekli olan `torch`, `transformers`, `unsloth` gibi temel kütüphaneleri tek komutla yükleyin:
    ```bash
    pip install -r requirements.txt
    ```

### Kullanım Senaryoları ve Örnekler

**1. Türkçe Morfolojik Tokenizer Testi:**
Geliştirdiğimiz özel tokenizer, Türkçenin sondan eklemeli yapısını analiz ederek kelimeleri kök ve eklerine ayırır. Bu sayede modelin kelime dağarcığı (vocabulary) küçülürken, anlama kapasitesi artar ve eğitim maliyetleri düşer.
```bash
python src/tokenizer/morfo_tokenizer.py "Türkiye'nin geleceği, satır aralarına gizlenmiş kodlarda ve algoritmik düşüncede yatmaktadır."
```

**2. Veri Damıtma (Distillation) Simülasyonu:**
Büyük öğretmen modellerden (Teacher Models), küçük ve çevik öğrenci modellere (Student Models) bilgi aktarımını simüle eden motorumuzu çalıştırın. Bu süreç, "Veri Damıtma" stratejimizin kalbidir.
```bash
python src/distillation/distiller.py
```

---

## 🏗️ Sistem Mimarisi ve Teknik Derinlik

ANKA-LLM, sıradan bir model eğitimi projesi değil, donanım kısıtlarına göre optimize edilmiş çok katmanlı bir yapay zeka işletim sistemidir. Mimari, üç ana sütun üzerine inşa edilmiştir:

```mermaid
graph TD
    subgraph Data_Layer [Katman 1: Veri Madenciliği ve İşleme]
    A1[Ham Veri Havuzu] -->|Temizleme & Ön İşleme| A2[Saf Metin];
    A2 -->|Morfolojik Analiz| A3[Kök-Ek Ayrıştırma];
    A3 -->|Vektörleştirme| A4[Optimize Embedding Uzayı];
    end
    
    subgraph Training_Layer [Katman 2: Eğitim ve Damıtma Motoru]
    B1[Öğretmen Model (GPT-4/Claude)] -->|Soru-Cevap Çiftleri| B2[Sentetik Veri Üretimi (Distilabel)];
    B2 -->|Bilgi Transferi| B3[Öğrenci Model (ANKA-7B)];
    B3 -->|LoRA & QLoRA| B4[Verimli Fine-Tuning (Unsloth)];
    end
    
    subgraph Inference_Layer [Katman 3: Milli Donanım ve Çıkarım]
    C1[Eğitilmiş Model] -->|Kuantizasyon (4-bit/2-bit)| C2[Sıkıştırılmış Model];
    C2 -->|vLLM Motoru| C3[Yüksek Hızlı Çıkarım];
    C3 -->|Gelecek Entegrasyon| C4[Yerli NPU/FPGA Donanımı];
    end
    
    Data_Layer --> Training_Layer
    Training_Layer --> Inference_Layer
```

1.  **Veri Katmanı:** Türkçenin dilbilgisi kurallarına (sondan eklemeli yapı) göre optimize edilmiş, kelime köklerini ve eklerini matematiksel olarak en verimli şekilde temsil eden özel bir veri işleme hattı.
2.  **Eğitim Katmanı:** Milyonlarca dolarlık GPU kümeleri yerine, akıllı algoritmalar (Unsloth) ve bilgi damıtma (Knowledge Distillation) teknikleriyle, devasa modellerin "aklını" küçük modellere aktaran eğitim motoru.
3.  **Çıkarım Katmanı:** Eğitilen modellerin, en düşük donanım kaynağında bile saniyede yüzlerce kelime üretebilmesini sağlayan (vLLM, Kuantizasyon) yüksek performanslı çalışma zamanı ortamı.

---

## 🧬 Teknolojik Yetkinlikler (Tech Stack)

Projemiz, "tekerleği yeniden icat etmek" yerine, dünyanın en ileri açık kaynak teknolojilerini alıp, onları kendi stratejik hedeflerimize göre modifiye etme ve birleştirme (orkestrasyon) felsefesini benimser:

| Teknoloji | Kullanım Amacı | Stratejik Seçim Nedeni |
| :--- | :--- | :--- |
| **Unsloth** | Eğitim (Fine-tuning) | Eğitim sürelerini %200 hızlandırması ve bellek tüketimini %70 azaltması sayesinde, kısıtlı GPU'larımızda bile dev modelleri eğitebiliyoruz. |
| **vLLM** | Çıkarım (Inference) | PagedAttention algoritması ile bellek yönetimini optimize ederek, aynı donanımda 24 kata kadar daha fazla işlem (throughput) yapabilmemizi sağlıyor. |
| **Distilabel** | Veri Üretimi (Synthetic Data) | Yüksek kaliteli insan verisi eksikliğini, yapay zeka tarafından üretilen ve doğrulanan sentetik verilerle (AI Feedback) kapatmak için. |
| **BitsAndBytes** | Kuantizasyon (Quantization) | Modelleri 32-bit yerine 4-bit hassasiyetine indirerek, model boyutunu 8 kat küçültüp tüketici sınıfı kartlarda bile çalıştırabilmek için. |

---

## 📂 Proje Yapısı ve Modülerlik

Proje, genişletilebilir ve bakımı kolay modüler bir yapıda tasarlanmıştır:

*   **[src/tokenizer/](src/tokenizer/):** Türkçeye özel geliştirilen, ekleri ayırt edebilen ve kelime dağarcığını optimize eden morfolojik tokenizer motorunun kaynak kodları.
*   **[src/distillation/](src/distillation/):** Büyük modellerden bilgi sağma, sentetik veri üretme ve bu veriyi öğrenci modele aktarma süreçlerini yöneten boru hatları (pipelines).
*   **[docs/](docs/):** Projenin teknik hafızası ve stratejik belgeleri.
    *   **[VERI_DAMITMA_PLANI.md](docs/VERI_DAMITMA_PLANI.md):** Veri işleme stratejimizin detayları.
    *   **[MILLI_NPU_YAZILIM_GEREKSINIMLERI.md](docs/MILLI_NPU_YAZILIM_GEREKSINIMLERI.md):** Gelecekte üretilecek yerli çipler için yazılım şartnamesi.

---

## 🗺️ Stratejik Yol Haritası (Roadmap)

Geleceği öngörmüyor, onu inşa ediyoruz. İşte çeyrek bazlı gelişim planımız:

### Q1 2026: Temel Atma ve Mimari
- [x] Proje vizyonunun, felsefesinin ve asimetrik stratejisinin belirlenmesi.
- [x] Morfolojik Tokenizer'ın iskelet yapısının kodlanması ve ilk testleri.
- [ ] İlk 100.000 adetlik yüksek kaliteli, Türkçe sentetik veri setinin (Altın Veri) üretilmesi.

### Q2 2026: İlk Prototip (ANKA-Alpha)
- [ ] 7 Milyar parametreli açık kaynak bir modelin (Llama/Mistral) Türkçe için özelleştirilmesi.
- [ ] Unsloth kütüphanesi entegrasyonu ile ilk fine-tuning deneylerinin yapılması.
- [ ] Modelin temel Türkçe dilbilgisi ve mantık testlerinden geçirilmesi.

### Q3 2026: Donanım Simülasyonu ve Optimizasyon
- [ ] Yerli NPU'nun olası komut setlerinin yazılım ortamında simüle edilmesi.
- [ ] 2-bit ve 1.58-bit kuantizasyon çalışmaları ile modelin aşırı sıkıştırılması (Extreme Compression).
- [ ] FPGA üzerinde modelin çekirdek parçalarının koşturulması deneyleri.

### 2027 ve Sonrası: Silikon Çağı ve Egemenlik
- [ ] Banttan çıkan ilk yerli işlemciler üzerinde "Native" (doğal) eğitim ve çıkarım süreçlerinin başlatılması.
- [ ] ANKA-LLM'in ulusal bir yapay zeka servisi olarak kamu ve özel sektöre açılması.

---

## ❓ Sıkça Sorulan Sorular (SSS)

**S: Neden sıfırdan bir "Foundation Model" eğitmiyoruz da var olanları kullanıyoruz?**
C: Sıfırdan model eğitmek (Pre-training), on binlerce H100 GPU ve yüz milyonlarca dolar elektrik maliyeti gerektirir. Şu aşamada bu kaynaklara sahip değiliz. Stratejimiz, "Tekerleği yeniden icat etmek" değil, mevcut en güçlü motorları (Llama, Mistral) alıp, onları "Türkçe Düşünen" ve "Türk Kültürüne Hakim" hale getirmektir. Bu, kaynak/etki oranı en yüksek stratejidir.

**S: Bu proje devlet destekli resmi bir proje mi?**
C: Şu an için tamamen açık kaynaklı, gönüllülük esasına dayalı bir **"Milli Teknoloji Topluluğu"** girişimidir. Amacımız, devletimizin donanım hamlesi (Çip Üretimi) tamamlandığında, o çipleri tam kapasiteyle kullanabilecek hazır, test edilmiş ve olgunlaşmış bir yazılım ekosistemini devlete teslim etmektir.

---

## 👨‍💻 Projenin Mimarı (The Architect)

**Bahattin Yunus Çetin**  
*IT Architect | Digital Sovereignty Strategist | Founder @ ANKA-LLM*

Şu anda Trabzon, Of'ta üniversite eğitimini sürdüren Bahattin Yunus Çetin; sadece kod yazan bir mühendis değil, teknolojinin jeopolitik etkilerini analiz eden bir stratejisttir. "Türkiye'nin Silikon Bağımsızlığı" vizyonunu, soyut bir hayalden somut bir teknik gerçekliğe dönüştürmeyi kendine misyon edinmiştir.

> "Bizim görevimiz, donanım gelene kadar yazılımın sınırlarını zorlamak ve o gün geldiğinde hazır olmaktır. **Building Turkey's Sovereign AI Ecosystem & NPU Optimized Architectures.**"

🔗 **Profesyonel Bağlantılar:**
*   [![GitHub](https://img.shields.io/badge/GitHub-bahattinyunus-black?style=flat&logo=github)](https://github.com/bahattinyunus)
*   [![LinkedIn](https://img.shields.io/badge/LinkedIn-Bahattin%20Yunus%20Çetin-blue?style=flat&logo=linkedin)](https://www.linkedin.com/in/bahattinyunus/)

---

## 🤝 Katkıda Bulunun (Contribution)

Bu dava sadece bir kişinin veya bir grubun değil, tüm Türkiye'nin davasıdır. Kod yazarak, veri temizleyerek, strateji geliştirerek veya sadece bu vizyonu yayarak katkıda bulunabilirsiniz.
Detaylar için: 👉 **[CONTRIBUTING.md](CONTRIBUTING.md)**

---

## 📈 Nihai Hedef: "Sıfırıncı Gün"

Bizim için "Sıfırıncı Gün", Türkiye'nin ilk yerli yapay zeka işlemcisinin fabrikadan çıktığı gündür. O güne kadar; en zeki, en verimli, en az enerji tüketen ve en rafine algoritmaları geliştirerek bekleyeceğiz. Donanım bariyeri kalktığı an, dünyadaki rakiplerimizi geçmeye hazır olacağız.

**"Yazılımda zayıf olanın, donanımda güçlü olması sadece parasal bir satın almadır; yazılımda güçlü olanın kendi donanımına kavuşması ise gerçek bir devrimdir."**

---
© 2025 ANKA-LLM Team | [LICENSE](LICENSE) | *Designed for Sovereignty*

---

<!-- ARAT-DYNAMICS-BRAND -->
<div align="center">

<h3>🦅 Anka Silicon Dynamics: Silikon Temelli Zeka Simülasyonu — SİSTEM TASARIMI</h3>

<p>
  <i>Disiplinler arası sistem düşüncesi ve ileri teknoloji odağında geliştirilen proje.</i>
</p>

<p>
  <a href="https://github.com/ARAT-DYNAMICS">
    <img src="https://img.shields.io/badge/ARAT_DYNAMICS-ENGINEERING-0B1F3A?style=for-the-badge" alt="Arat Dynamics Engineering" />
  </a>
  <a href="https://github.com/bahattinyunus/Anka-Silicon-Dynamics#readme">
    <img src="https://img.shields.io/badge/PROJECT%20FOCUS-S%C4%B0STEM%20TASARIMI-C8102E?style=for-the-badge" alt="PROJECT FOCUS: SİSTEM TASARIMI" />
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/OPEN_SOURCE-ARAT_DYNAMICS-1E293B?style=for-the-badge" alt="Open source by Arat Dynamics" />
  </a>
</p>

<p>
  <strong>Building What Comes Next</strong><br/>
  <sub>Tasarım &amp; Mühendislik: <a href="https://github.com/ARAT-DYNAMICS"><strong>Arat Dynamics</strong></a> &nbsp;·&nbsp; <a href="https://github.com/bahattinyunus"><strong>Bahattin Yunus ÇETİN</strong></a></sub>
</p>

<p>
  <sub><a href="https://github.com/bahattinyunus/Anka-Silicon-Dynamics#readme">↑ Başa Dön</a></sub>
</p>

</div>
<!-- /ARAT-DYNAMICS-BRAND -->
