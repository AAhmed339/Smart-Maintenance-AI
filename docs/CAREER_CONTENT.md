# Career content — Smart-Maintenance-AI

> Personal portfolio project built on synthetic data and the public AI4I 2020 dataset. Not work experience.

## CV bullets (EN)

- Built a facility-maintenance analytics platform (Python, SQLite star schema, Streamlit, Power BI kit) covering SLA, MTTR/MTBF, cost and spare parts over 8,470 simulated work orders, with daily, weekly and monthly reports.
- Trained a bilingual (Arabic/English) ticket classifier (TF-IDF + logistic regression) that reached 0.914 accuracy on a temporal hold-out against 0.823 for keyword rules. A confidence-based policy routes 92% of tickets automatically at 0.99 accuracy.
- Built failure-prediction models: an asset-risk ranking whose top 10% has 1.5× the base failure rate, and an AI4I machine-failure model with PR-AUC 0.88 (95% CI 0.80–0.94) using a cost-based threshold, with SHAP explanations.
- Showed that work orders waiting for spare parts met the resolution SLA 10% of the time against 96% for the rest, pointing to parts stock as the main lever.

## السيرة الذاتية (AR)

- بنيت منصة تحليلات صيانة مرافق (Python، ومخطط نجمي في SQLite، وStreamlit، وحزمة Power BI) تغطي مستوى الخدمة وMTTR وMTBF والتكاليف وقطع الغيار، على 8,470 أمر عمل محاكى، مع تقارير يومية وأسبوعية وشهرية.
- طوّرت مصنّف بلاغات ثنائي اللغة بدقة 0.914 على اختبار زمني، مقابل 0.823 لقواعد الكلمات المفتاحية. ويوجّه 92% من البلاغات آليًا بدقة 0.99.
- بنيت نماذج تنبؤ بالأعطال: ترتيب لخطر الأصول، أعلى 10% منه يبلغ معدل عطلها 1.5 ضعف المعدل العام، ونموذج AI4I بقيمة PR-AUC ‏0.88 وعتبة مبنية على التكلفة وتفسير SHAP.

## LinkedIn post (EN)

New portfolio project: **Smart-Maintenance-AI** 🛠️

Facility maintenance runs on tickets, so I built the full analytics loop on documented synthetic data:
• An SQLite star schema with SLA, MTTR, MTBF, cost and parts KPIs
• An executive dashboard and a supervisor dashboard (Arabic/English)
• A bilingual ticket classifier: 0.91 accuracy, and 92% of tickets routed automatically at 0.99 accuracy
• A failure-risk ranking, plus a machine-failure model on the public AI4I dataset (PR-AUC 0.88)

The most useful finding was not a model. Work orders waiting for spare parts met the SLA 10% of the time, against 96% for the rest.

I also report what did not work: the risk model did not reliably detect the overdue-PM effect I built into the simulator.

Code: github.com/AAhmed339/Smart-Maintenance-AI

## منشور LinkedIn (AR)

مشروع جديد في ملف أعمالي: **Smart-Maintenance-AI** 🛠️
منصة تحليلات لتشغيل وصيانة المرافق مبنية على بيانات اصطناعية موثقة:
• مؤشرات مستوى الخدمة وMTTR وMTBF والتكلفة
• لوحة للإدارة ولوحة للمشرف بالعربية والإنجليزية
• تصنيف آلي للبلاغات بدقة 0.91
• ترتيب الأصول حسب خطر التعطل

أهم نتيجة: الأوامر المنتظرة لقطع الغيار التزمت بمستوى الخدمة 10% فقط، مقابل 96% لغيرها.

## Interview pitch (60 s)

"I simulated two years of maintenance work orders with known mechanisms, so I could check whether the analytics find the truth. The dashboards cover SLA, MTTR and MTBF. The biggest operational insight was parts availability. On the AI side, a character n-gram classifier routes Arabic and English tickets, and I set a confidence policy that sends uncertain ones to a human. I'm candid that the risk model recovered age and seasonality but not the overdue-PM effect, and I can explain why."
