# 🤖 RL Agent Baselines

**Reinforcement Learning ile Kendi Kendine Öğrenen Yapay Zeka Ajanları**

<p align="center">
  <img src="assets/rl_architecture.png" alt="RL Architecture" width="600"/>
</p>

---

## 🎯 Proje Hakkında

Bu proje, **Pekiştirmeli Öğrenme (Reinforcement Learning)** algoritmalarını kullanarak yapay zeka ajanları eğitir. Ajan, bir ortamda deneme-yanılma yoluyla en iyi stratejiyi öğrenir.

### Pekiştirmeli Öğrenme Nedir?

Tıpkı bir bebeğin yürümeyi öğrenmesi gibi:
- 🚶 Dengede kalırsa → **Ödül** alır (iyi!)
- 🤕 Düşerse → **Ceza** alır (kötü!)
- 🧠 Zamanla en iyi hareketi öğrenir

---

## 🎮 CartPole Ortamı

<table>
<tr>
<td width="60%">

**Görev:** Bir araba üzerindeki çubuğu dengede tutmak

**Kurallar:**
- Ajan arabayı **sola** veya **sağa** hareket ettirebilir
- Her adımda çubuk düşmezse **+1 puan** kazanır
- Çubuk 15° eğilirse veya araba sınırı aşarsa oyun biter
- **Maksimum skor:** 500 puan

</td>
<td width="40%">

```
      │
      │  ← Çubuk (dengede tutulacak)
      │
   ┌──┴──┐
   │     │ ← Araba
───┴─────┴───
  ◄─────────►
   Hareket
```

</td>
</tr>
</table>

---

## 🧠 Kullanılan Algoritmalar

### PPO (Proximal Policy Optimization)
> "Şu an yaptığımı nasıl geliştirebilirim?"

- Doğrudan **politika** öğrenir (hangi durumda ne yapmalı)
- Hızlı ve kararlı öğrenme
- Basit problemlerde çok etkili

### DQN (Deep Q-Network)
> "Her eylemin değerini hesaplayayım"

- **Değer fonksiyonu** öğrenir (her eylem ne kadar iyi)
- Deneyim tekrarı (Experience Replay) kullanır
- Karmaşık problemlerde güçlü

---

## 📊 Sonuçlar

### PPO Hyperparameter Karşılaştırması

<p align="center">
  <img src="assets/ppo_comparison.png" alt="PPO Comparison" width="700"/>
</p>

### PPO vs DQN

<p align="center">
  <img src="assets/ppo_vs_dqn.png" alt="PPO vs DQN" width="700"/>
</p>

### Performans Tablosu

| Algoritma | Konfigürasyon | Ortalama Ödül | Başarı Oranı |
|-----------|---------------|---------------|--------------|
| **PPO** | baseline | **500 / 500** | ✅ 100% |
| **PPO** | high_lr | 500 / 500 | ✅ 100% |
| **PPO** | low_gamma | 500 / 500 | ✅ 100% |
| **DQN** | baseline | ~10 / 500 | ⏳ Öğreniyor |

> **🏆 En İyi:** PPO Baseline (`lr=3e-4`, `gamma=0.99`, `n_steps=2048`)

---

## 🔬 Hyperparametreler

| Parametre | Açıklama | PPO Değeri | DQN Değeri |
|-----------|----------|------------|------------|
| `learning_rate` | Öğrenme hızı | 3e-4 | 1e-4 |
| `gamma` | Gelecek ödüllerin önemi | 0.99 | 0.99 |
| `n_steps` | Her güncelleme için adım | 2048 | - |
| `buffer_size` | Deneyim belleği boyutu | - | 100000 |

---

## 🚀 Kurulum ve Kullanım

```bash
# 1. Klonla
git clone https://github.com/kullanici/rl-agent-baselines.git
cd rl-agent-baselines

# 2. Virtual environment oluştur
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# 3. Bağımlılıkları kur
pip install -r requirements.txt

# 4. Eğitimi başlat
python src/train_ppo.py --experiment ppo_baseline --timesteps 100000

# 5. TensorBoard ile görselleştir
tensorboard --logdir logs/tensorboard
```

---

## 📁 Proje Yapısı

```
RL_Agent/
├── 📂 assets/            # README görselleri
├── 📂 configs/           # Hyperparameter ayarları
├── 📂 experiments/       # Deney çalıştırma scriptleri
├── 📂 logs/              # TensorBoard logları
├── 📂 models/            # Eğitilmiş modeller
├── 📂 results/           # Reward grafikleri
├── 📂 src/               # Ana kodlar
│   ├── train_ppo.py      # PPO eğitim
│   ├── train_dqn.py      # DQN eğitim
│   └── evaluate.py       # Model değerlendirme
├── 📂 utils/             # Yardımcı fonksiyonlar
└── requirements.txt      # Bağımlılıklar
```

---

## 🛠️ Teknolojiler

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Gymnasium-0.29+-green?logo=openai&logoColor=white" />
  <img src="https://img.shields.io/badge/Stable--Baselines3-2.2+-orange?logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/TensorBoard-2.15+-red?logo=tensorflow&logoColor=white" />
</p>

---

## 📚 Daha Fazla Öğren

- 📖 [Stable-Baselines3 Dokümantasyonu](https://stable-baselines3.readthedocs.io/)
- 🎮 [Gymnasium Ortamları](https://gymnasium.farama.org/)
- 🧠 [PPO Makalesi](https://arxiv.org/abs/1707.06347)
- 🎯 [DQN Makalesi](https://arxiv.org/abs/1312.5602)

---

## 📄 Lisans

MIT License - Detaylar için [LICENSE](LICENSE) dosyasına bakın.

---

<p align="center">
  <b>⭐ Beğendiyseniz yıldız vermeyi unutmayın!</b>
</p>
