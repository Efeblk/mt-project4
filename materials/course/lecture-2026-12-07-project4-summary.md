# NLP Final Lecture — Project 4 Rehberi ve Kontrol Listesi

**Ders:** NLP Final Lecture (Machine Translation – Part 2)  
**Öğretim Üyesi:** Yiğit Bekir Kaya (İstinye Üniversitesi / İSÜ)  
**Kayıt Tarihi:** 7 Aralık 2026  
**Kaynak:** `NLP Final Lecture-20261207_095147-Meeting Recording.mp4` (1:47:33)  
**Tam Transkript:** [lecture-2026-12-07-transcript.md](lecture-2026-12-07-transcript.md)

> **Önemli Not (Hoca'nın uyarısı, `01:42:40`):** Hoca Blackboard'da duyuru paylaşacağını ancak vizeleri okuduğu için duyurunun **4 gün kadar geç** gelebileceğini, bu yüzden öğrencilerin **öncelikle bu dersin sunum slaytlarına ve derste konuşulanlara dayanarak** 4. projeye başlaması gerektiğini özellikle vurguladı.

---

## 1. Tarih, Takvim ve İdari Kurallar

| Konu | Kural / Detay |
| :--- | :--- |
| **Sunum Tarihi** | **Gelecek hafta** (bu ders dönemin son dersi; gelecek hafta 4. proje sunumlarıyla dönem bitiyor — `01:45:15`). |
| **Çalışma Şekli** | Partner / grup ile (önceki projelerde olduğu gibi). |
| **Google Sheet (Zorunlu!)** | ASR projesinde kullanılan aynı paylaşımlı Google Sheet'e **4. proje sekmesi (tab)** eklenecek. **Kaynak dil, hedef dil, veri seti (dataset)** ve muhtemelen **değerlendirme kriteri (evaluation criteria)** sütunları doldurulmalı. |
| **Not Kırılma Uyarısı** | Google Sheet'i **sunumdan önce doldurmayan grupların notu kırılacak** (`01:44:25`). |
| **Dil Çifti Benzersizliği (Unordered Tuple)** | İki grup aynı dil çiftini seçemez — **yön ters olsa bile**! Örn. bir grup `Arapça -> Farsça` seçtiyse başka bir grup `Farsça -> Arapça` seçemez (`01:44:45`). |

---

## 2. Proje 4'ün Zorunlu Temel Gereksinimleri (Baseline)

### A. Dil Çifti ve Problem Tanımı (Slayt 11 & Slayt 19, `01:03:20` & `01:41:25`)
- **İngilizce içermeyen nadir bir çeviri yönü seçin:** Hem kaynak hem hedef dil **non-English** olmalı ve paralel verinin kıt (scarce) olduğu nadir bir yön olmalı.
  - Dersteki örnek: `Arapça -> Endonezce` (İngilizce ne kaynakta ne hedefte var).
  - Not: Dilin lehçesini/varyantını net belirtin (örn. sadece "Dutch" değil `Netherlands Dutch` / `Belgian Dutch` / `Afrikaans`; resmi dataset ararken `Azerbaijani` gibi resmi etiketleri kullanın — `01:36:40`).
- **Yönü ok ile gösterin:** `Source -> Target` (örn. `Arabic -> Indonesian`).
- **Gerçekçi bir kullanım senaryosu kurun (Slayt 19 — "Who needs it?"):** Rastgele bir çift seçmek yerine *kimin ihtiyacı var, hangi domain (haber, tıp, altyazı vb.) ve paralel verinin neden kıt olduğu* kanıtıyla açıklanmalı.
- **Kendi veri setinizi (dataset) seçin:** ASR projesinde 1 non-English dil + dataset seçtiğiniz gibi, burada 2 non-English dil için paralel dataset seçip Google Sheet'e yazın (`01:43:45`).

### B. Karşılaştırılacak İki Yaklaşım (Slayt 11 & `01:04:00`, `01:08:50`)
Seçtiğiniz `X -> Y` yönünde **her iki rotayı da kurup karşılaştırmanız gerekiyor**:
1. **English-Pivot Baseline (2 geçiş / 2 pass):**
   - `X -> English` (pass 1) ardından `English -> Y` (pass 2)
   - Örnek: `Arapça -> İngilizce -> Endonezce`
2. **Direct Translation Model (1 geçiş / 1 pass):**
   - `X -> Y` doğrudan çeviri modeli
   - Örnek: `Arapça -> Endonezce`
- **Aynı held-out (görülmemiş) test cümleleri** üzerinde iki sistemi/rotayı karşılaştırın (Slayt 19 — *"Two systems or routes translating the same held-out messages"*).
- **Yön değişince ne değiştiğini açıklayın:** Yönü tersine çevirseniz sistem tercihinizin ve zorlukların neden değişeceğini açıklamanız gerekiyor (Slayt 12 & Slayt 19 — `WMT26` örneğinde `Ar -> Id` kazananı `NERDS_NITS (30.51 BLEU)`, `Id -> Ar` kazananı `FARABI (18.72 BLEU)`).

### C. Değerlendirme (Evaluation / Evals) Gereksinimleri (`01:06:15`, `01:21:00–01:29:00`, `01:41:50`)
1. **BLEU (ve varsa METEOR) sadece baseline'dır:**
   - Morfolojik olarak zengin veya hizalanması zor dillerde (Arapça, Türkçe vb.) ve rol değişimlerinde (*müze -> belediye* örneği) BLEU yanıltıcıdır; hatta kaynak metni aynen kopyalayan kırık modeller bile named entity'ler yüzünden >0 BLEU alabilir (`01:40:40`).
2. **LLM-as-a-Judge ZORUNLUDUR (Baseline'ın parçası, `01:24:00`):**
   - Slayt 15'teki **3 turlu protokol** ("modern way of doing things"):
     - **Tur 1 — Read the source (Referans gizli, sistem adları gizli):** Orijinal kaynak görünür, iki aday çeviri (`A`, `B`) anonimleştirilir. Judge katılımcıları/eylemleri/detayları işaretler ve `A`, `B`, `tie` veya `review` (düşük güven -> insan incelemesi) seçer. Puanlama (scoring) değil **sıralama (ordering)** yapılır.
     - **Tur 2 — Swap A and B (Pozisyon yanlılığını giderme):** **Yeni bir oturumda (fresh session)** `A` ve `B` yer değiştirilir. Aynı metin kazanıyorsa judge tutarlı/tarafsızdır (*"judging the judge"*).
     - **Tur 3 — Reveal the reference:** Referans çeviri gösterilip kaynakla tekrar kontrol edilir; çakışma varsa iki dilli insan incelemesi (**bilingual review**) için işaretlenir.
   - **Kalibrasyon (Slayt 15):** Judge, her yönde held-out örnekler üzerinde bağımsız iki dilli kararlara karşı kalibre edilmeli; skorlarına güvenmeden önce anlaşmazlıklar incelenmeli.
3. **Cohen's Kappa ZORUNLUDUR (`01:27:00`):**
   - Hoca açıkça söyledi: *"Cohen's Kappa. You also need to include it whenever you are doing an LLM-as-judge."* (Pozisyon swap tutarlılığı, insan-judge veya çoklu judge anlaşmazlığı ölçümü için.)
4. **Confidence Interval (Güven Aralığı) ve Hata Analizi (Error Analysis) (`01:35:45`, `01:40:20`):**
   - Önceki sunumlardaki gibi **confidence interval**'ları unutmayın / düzeltin.
   - **En azından repo'nuzda** (ve sunumda) Slayt 18'deki gibi (`Model | Output | What happened?`) **nitel hata analizi (error analysis) tabloları** olmalı; çıktı dilinin gerçekten hedef dil olup olmadığı bile kontrol edilmeli (örn. `QwenMT`'nin Türkçe `"O içer"` cümlesini Belçika Felemenkçesine aynen `"O içer"` diye kopyalaması).
   - Bu kısım doğrudan hocanın **"technical depth"** notlama metriğine etki ediyor.

---

## 3. Ekstra Puan (Bonus) Fırsatları

Hoca ders boyunca **6 farklı bonus / ekstra not** fırsatı saydı:

1. **Çift Yönlü Çalışma (`X -> Y` ve `Y -> X`) (`01:08:30`, `01:44:50`):**
   - Tek yön (`X -> Y` + `X -> En -> Y` pivot) yeterlidir; ama ters yönü (`Y -> X` + `Y -> En -> X` pivot) de yaparsanız ayrı bir görev sayılır ve **bonus** alırsınız.
2. **LLM-as-a-Judge için `Jev` Kullanmak (`01:23:30–01:24:30`):**
   - Standart LLM-as-a-judge zorunlu baseline; ama düşük güven durumunda `"review"` demek üzere kalibre edilmiş **Jev** modelini de denerseniz **ekstra not** alırsınız (API'de daha ucuz, hızlı ve bazen daha doğru).
3. **Multi-Model Judge Council + Kappa Analizi ("Bonus upon bonus", `01:27:10–01:29:00`):**
   - Tek bir judge yerine birden fazla farklı modelden (ör. GPT, Claude, Kimi, Astra — *not: hoca "Fable" çok pahalı olduğu için kullanmayın dedi*) bir **hakem konseyi (council)** kurup çoğunluk sıralaması almak ve aralarındaki **Cohen's Kappa** anlaşmazlığını raporlamak (*sürekli %100 anlaşan modeller yerine farklı görüş verebilen modelleri birleştirmek*).
4. **Target-Language Tag ile Çok Dilli (Multilingual / One-to-Many) Model Yaklaşımı (`01:03:20`):**
   - T5 tarzı hedef dil etiketi (`DE`, `NL` vb.) kullanan çok dilli bir yaklaşım seçmek zor olduğu için **ekstra puan** getirir.
5. **Zorlu Bir Dil (ör. Çince) veya Altyazı Çevirisi (Subtitle Translation) (`01:15:10`, `01:35:20`):**
   - Çince gibi isim/anlam tuzakları olan zor dillerde *yaşadığınız gerçek sorunları hikayeleştirip kanıtlarsanız* ekstra not alabilirsiniz.
   - Altyazı çevirisinde dramatik vurguyu (dramatic reveal) kelime sırası değişirken bozmamak gibi daha zor görevler de **bonus** olarak sayılıyor.
6. **Başka Bir Grupla Test Planı Değiş Tokuşu (`01:41:30`, Slayt 19):**
   - Başka bir grubun uygulayabileceği bir test yazıp farklı gruplarla karşılıklı test yapmak **opsiyonel ekstra**.

---

## 4. Sunum ve Repo İçin Hocanın Özellikle Uyardığı Noktalar

- **Hikaye Anlatın (Sıkıcı Olmayın — `01:35:30`):** Sadece skor tablosu okuyup geçmeyin. Seçtiğiniz dil çiftinde hangi dilsel sorunlarla karşılaştığınızı (cinsiyet zamiri belirsizliği, özel isimlerin düz çevrilmesi, özne-nesne/rol ters dönmesi, kaynak metnin kopyalanması, bağlam eksikliği gibi) somut örneklerle anlatın.
- **Repo'da Hata Analizi Tablosu Şart (`01:40:20`):** *"At least in your repo"* — bozuk veya şaşırtıcı model çıktılarını tablo halinde koyup neden başarısız olduğunu açıklayın ("technical depth" metriği).
- **Sunumda Çift Taraflı Düşünme (Slayt 19):**
  1. **Who needs it?** (Kaynak varyantı -> hedef varyantı, domain, paralel verinin kıt olduğuna dair kanıt)
  2. **What changes?** (Aynı held-out mesajları çeviren iki sistem veya rota: Direct vs. English Pivot)
  3. **What counts as success?** (Korunması gereken somut bir olgu/fact, iki dilli hakem/bilingual reviewer, daha fazla bağlam istemek için bir sebep — ör. `"seal"` / `"O içer"` gibi belirsiz durumlar)
  4. **Yön tersine çevrilse ne değişirdi?**

---

## 5. Dersteki İlgili Slayt Görüntüleri

Kayıttan çıkarılan ilgili slaytlar:
- **Slayt 11 — Give Project 4 a source and a destination:** [slide_11_project4_routes.jpg](slides/slide_11_project4_routes.jpg)
- **Slayt 12 — Reversing the languages changes the winner (WMT26):** [slide_12_reversing_languages.jpg](slides/slide_12_reversing_languages.jpg)
- **Slayt 15 — Give the judge evidence it can check (3-pass LLM-as-judge):** [slide_15_llm_as_judge.jpg](slides/slide_15_llm_as_judge.jpg)
- **Slayt 17 — Hy-MT3 recognizes a person in a headline:** [slide_17_hymt3.jpg](slides/slide_17_hymt3.jpg)
- **Slayt 18 — Does "O içer" tell us who is drinking? (Error analysis örneği):** [slide_18_o_icer_error_analysis.jpg](slides/slide_18_o_icer_error_analysis.jpg)
- **Slayt 19 — Design the first test for your pair (Project 4 özeti):** [slide_19_design_first_test.jpg](slides/slide_19_design_first_test.jpg)
