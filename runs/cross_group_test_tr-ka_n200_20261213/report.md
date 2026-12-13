# Cross-group route test

## tur_Latn->kat_Geor (n=200, facebook/nllb-200-distilled-600M, beam 4)

| Route | BLEU | chrF++ | low script share | unseen chars | source copy | English leak |
|---|---|---|---|---|---|---|
| direct | 25.18 | 40.30 | 4 | 2 | 0 | 0 |
| pivot | 27.12 | 42.06 | 2 | 4 | 0 | 0 |
| oracle_pivot | 31.80 | 46.62 | 4 | 0 | 0 | 0 |

Pivot pass 1 vs human English: BLEU 39.69.
- direct minus pivot: BLEU -1.93 [-3.66, -0.42] *
- oracle minus pivot: BLEU +4.69 [+3.41, +6.09] *

Items to read by hand (unseen characters first):

| route | item | script share | unseen | copy | leak | output |
|---|---|---|---|---|---|---|
| pivot | 6 | 0.889 | ჱჲ | False | False | კაჱა, ფვ ნაოპაგთ ჟჲბჲნკა, კჲი ოპვრთგა ჟ Wi-Fi-ს. |
| direct | 43 | 0.96 | бит | False | False | 802.11n-ის სიჩქარე მნიშვნელოვნად უფრო სწრაფია, ვიდრე მისი წინამორბედი, რომლის მაქსიმალური  |
| pivot | 71 | 0.963 | Y | False | False | პრემიერ-მინისტრმა სტივენ ჰარპერმა, ორშაბათს PYO-ში HSYH-ის ლიდერ ჯეკ ლეიტონთან 25 წუთიანი  |
| direct | 71 | 0.966 | Y | False | False | პრემიერ-მინისტრმა, სტივენ ჰარპერმა PYO-ში HSYH-ის ლიდერ ჯეკ ლაიტონთან 25 წუთიანი შეხვედრის |
| pivot | 109 | 1.0 | ჱჲ | False | False | რჲი ოპაგთ პჲლთჱა ნა ოლდჟმჲბლთ-ნტპთგრა კჲლაგარა 150 მეტრ წინ. |
| pivot | 178 | 1.0 | ჱჲ | False | False | ჱა სპრინგბჲკნთრვ, ოჲჟლვეა ოჲჟლვეა ოჲჟლვეა ჱა ოჲჟლვეა. |
| direct | 171 | 0.623 |  | False | False | 2015 წლის ბოლოს TogiNet-მა AstroNet Radio შექმნა გვერდითი სადგურად. |
| pivot | 171 | 0.63 |  | False | False | 2015 წლის ბოლოს, TogiNet-მა დააარსა AstroNet Radio გვერდითი სადგურად. |
| direct | 109 | 0.654 |  | False | False | პოლიციამ 150 მეტრში შავი Oldsmobile Intrigue-ის მანქანა დააყენა. |
| direct | 23 | 0.712 |  | False | False | ფილმიდან ორი სიმღერა, Audition (The Fools Who Dream) და City of Stars, იყო ნომინირებული სა |

## kat_Geor->tur_Latn (n=200, facebook/nllb-200-distilled-600M, beam 4)

| Route | BLEU | chrF++ | low script share | unseen chars | source copy | English leak |
|---|---|---|---|---|---|---|
| direct | 19.50 | 40.07 | 0 | 4 | 0 | 0 |
| pivot | 21.19 | 41.33 | 0 | 5 | 0 | 0 |
| oracle_pivot | 33.93 | 52.97 | 0 | 3 | 0 | 0 |

Pivot pass 1 vs human English: BLEU 29.04.
- direct minus pivot: BLEU -1.69 [-2.94, -0.36] *
- oracle minus pivot: BLEU +12.74 [+10.82, +14.74] *

Items to read by hand (unseen characters first):

| route | item | script share | unseen | copy | leak | output |
|---|---|---|---|---|---|---|
| direct | 23 | 0.942 | ემნოს城星 | False | False | Filmden iki şarkı, მოსმენ (Rüya gören insanlar) ve 星城, en iyi orijinal şarkı nominasyonlar |
| direct | 133 | 1.0 | û | False | False | Ortaklar durumu düzeltmeye çalıştılar, ama mahkûmların talepleri anlaşılmamıştı. |
| direct | 135 | 1.0 | û | False | False | Kısa bir süre sonra, demonstrasyonlarla donatılmış bir grup mahkumlar mahalleye girdi ve m |
| direct | 189 | 1.0 | ë | False | False | Fransız operasında Camille Saint-Saëns'in gösterdiği film, uyuşturucu ve Japonya sevgisiyl |
| pivot | 74 | 1.0 | $ | False | False | Ancak Başbakan John Howard'ın söylediği gibi, bu eylem sadece hastane binalarının Tasmaniy |
| pivot | 132 | 1.0 | û | False | False | Yaralılar hastaneye götürüldükten sonra, savaşlar bittikten sonra, bahçede kalan yaklaşık  |
| pivot | 133 | 1.0 | û | False | False | Ortacılar durumu çözmeye çalıştılar, ama mahkûmların talepleri net değildi. |
| pivot | 135 | 1.0 | û | False | False | Kısa süre sonra protestocuların bir yürüyüşü avluya geldi ve mahkûmları gözyaşı gazı kulla |
| pivot | 189 | 1.0 | ë | False | False | Camille Saint-Saëns'in Fransız operası, uyuşturucu ve Japonya sevgisiyle hayatı tahmin edi |
