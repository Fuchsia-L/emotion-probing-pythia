"""Phase 2: 验证 + 可视化
需要先跑完 Phase 1，加载 emotion_probing_phase1.pt

Env vars:
  EMOTION_PROBE_DATA_DIR     — base data dir (default: ./data)
  EMOTION_PROBE_PHASE1_CKPT  — phase 1 checkpoint path
                                (default: $EMOTION_PROBE_DATA_DIR/emotion_probing_phase1.pt)
  EMOTION_PROBE_FIG_DIR      — output figure dir (default: ./figures)
"""

# ============================================================
# Cell 1: 加载 Phase 1 结果 + 模型
# ============================================================
import os
from pathlib import Path
import torch
import transformer_lens as tl
import numpy as np
import json

DATA_DIR = Path(os.environ.get("EMOTION_PROBE_DATA_DIR", "./data"))
CKPT_PATH = os.environ.get(
    "EMOTION_PROBE_PHASE1_CKPT",
    str(DATA_DIR / "emotion_probing_phase1.pt"),
)
FIG_DIR = Path(os.environ.get("EMOTION_PROBE_FIG_DIR", "./figures"))
FIG_DIR.mkdir(parents=True, exist_ok=True)

device = "cpu"
model = tl.HookedTransformer.from_pretrained("pythia-410m", device=device)

data = torch.load(CKPT_PATH, weights_only=False)
emotion_vectors = data["emotion_vectors"]
emotion_vectors_clean = data["emotion_vectors_clean"]
TARGET_LAYER = data["target_layer"]
EMOTIONS = data["emotions"]
SKIP_TOKENS = 50

print(f"Loaded {len(EMOTIONS)} emotion vectors, layer {TARGET_LAYER}")

# ============================================================
# Cell 2: 新验证集（每类 10 个，完全不同于训练集）
# ============================================================
validation_stories = {
    "happy": [
        "The twins burst through the door waving their report cards, each one decorated with gold stars and handwritten praise. Their father caught them mid-leap, spinning them around until the kitchen filled with breathless squeals and the dog started barking in confused solidarity.",
        "After months of failed attempts, the sourdough finally rose perfectly, its golden crust crackling as she pulled it from the oven. She stood there holding the warm loaf like a trophy, grinning at absolutely no one.",
        "The email said his paper had been accepted to the conference. He read it four times, then walked to the window and just stood there watching pigeons, his reflection smiling back at him like an idiot.",
        "The kids had pooled their allowance money to buy her a lopsided ceramic mug that said 'World's OK-est Mom.' She laughed so hard she cried, then drank every morning coffee from it for the next three years.",
        "He hadn't ridden a bike in twenty years, but the moment he pushed off and felt the wind against his face, something ancient and buoyant unlocked in his chest. He pedaled faster, laughing into the open air.",
        "The rescue dog, after six weeks of hiding under furniture, finally fell asleep with her head on his lap. He didn't move for two hours, his hand resting on her ribs, feeling each trusting breath.",
        "She found the acceptance letter wedged behind her desk drawer, six months after the deadline. It didn't matter anymore—she'd already gotten in elsewhere—but she held it to her chest and whispered 'I knew it.'",
        "The street musician finished his set and a little girl walked up and placed a dandelion in his guitar case. He looked at it sitting there among the coins and felt something bloom behind his sternum.",
        "After the power outage, the whole neighborhood dragged chairs into the street and shared flashlights and wine. Strangers traded stories until midnight, their laughter echoing off the dark houses.",
        "He opened the time capsule they'd buried in fifth grade and found a crayon drawing of the two of them as astronauts. He sent his old friend a photo, and within seconds his phone was ringing.",
    ],
    "sad": [
        "The landlord had already changed the locks. She stood in the hallway with her suitcase, staring at the door that used to be hers, listening to someone else's music playing inside.",
        "He kept his father's voicemail on his phone for three years, playing it whenever the apartment felt too quiet. One day his phone updated and the file corrupted. He sat on the kitchen floor for an hour.",
        "The playground had been paved over for a parking lot. She drove past it every day on her commute, and every day a small, heavy thing shifted in her chest that she couldn't name.",
        "At the reunion, everyone asked about his wife. He smiled and redirected the conversation each time, his drink getting warmer in his hand as the evening stretched into something he had to survive.",
        "The last page of her grandmother's recipe book was blank except for a penciled note: 'For when you're ready.' She had waited too long to ask what it meant.",
        "He found his childhood dog's collar in a moving box, the leather cracked and the tag still legible. He held it for a moment, then placed it back in the box and sealed it shut with extra tape.",
        "The hospital room was full of flowers that no one would take home. The nurse moved them to the hallway one by one, their colors absurdly cheerful against the empty bed.",
        "She watched the last train pull away, knowing he was on it, knowing he hadn't looked back. The platform emptied around her until she was the only point of stillness in the station.",
        "The journal entries stopped on March 14th. The remaining pages were crisp and untouched, a silence that said more than anything written before it.",
        "He built the treehouse alone, following the plans they'd drawn together. When it was finished, he sat inside it with two cups of cocoa, watching the sun go down through the little window.",
    ],
    "anxious": [
        "The MRI machine hummed around her, a claustrophobic tube of noise and white light. She focused on breathing, but every clang of the magnets sent a fresh jolt of electricity through her locked muscles.",
        "He checked the rearview mirror and saw the same black sedan that had been behind him for the last forty minutes, maintaining the exact same distance through every turn.",
        "The ice groaned beneath her boots like a living thing. She could see the dark water moving underneath, and each step felt like a negotiation with something that had no reason to be generous.",
        "The text from an unknown number contained her home address, her daughter's school name, and a single emoji. She stared at the screen, her thumb hovering over the call button, unable to press it.",
        "He woke to the smoke detector's shriek and saw orange light dancing under the bedroom door. The handle was hot. He pulled his hand back and looked at the window, two stories above the concrete.",
        "The turbulence hit without warning, sending drinks and papers into the air. The seatbelt sign flashed as the plane dropped again, and she felt her stomach float free of her body.",
        "Something was wrong with the brakes. He pumped the pedal three times and felt nothing but a soft, spongy resistance as the hill steepened and the intersection at the bottom grew larger.",
        "The doctor paused too long before speaking. In that three-second gap, she lived through every possible sentence that could follow, each one worse than the last.",
        "He heard his daughter scream from the backyard and ran outside to find her standing frozen, staring at the ground. The coiled shape in the grass was already rattling.",
        "The elevator stopped between floors and the lights went out. She pressed every button, then stood perfectly still, listening to the cables creak above her in the absolute dark.",
    ],
    "calm": [
        "The client called screaming about a missed deadline. Rosa listened, took notes, and when he paused for breath she walked him through a revised timeline with two checkpoints. He agreed and hung up. She closed her notebook and moved to the next task on her list.",
        "His car spun on the black ice and came to rest facing the wrong direction. He sat for a moment, checked that nothing hurt, then slowly reversed into the correct lane and continued driving five miles under the speed limit, his hands steady at ten and two.",
        "The restaurant critic published a brutal review of her new menu. Chef Wen read it over her morning coffee, circled the three complaints that had merit, and pinned them to the kitchen board. She told her sous chef they'd be adjusting the sauce ratios before dinner service.",
        "A storm knocked out the internet two hours before his thesis was due. Kai saved the file to a USB drive, walked to the campus library in the rain, and submitted it from a public computer with forty minutes to spare. He dried his glasses on his shirt and walked home.",
        "The auditors found a discrepancy in the books. Yara pulled the last six months of receipts, spread them across the conference table, and traced the error to a duplicate invoice from October. She corrected it, documented the fix, and emailed the auditors before lunch.",
        "Her toddler threw a full bowl of oatmeal on the floor, then looked at her with a testing grin. Marta picked up the bowl, wiped the floor with a kitchen towel, made a second portion, and set it down without a word. The toddler ate the second bowl.",
        "The lab mouse escaped its cage during the experiment. Instead of chasing it, Dr. Lin closed the room's door, placed a few pellets near the cage opening, and continued recording data at his desk. The mouse returned in twelve minutes.",
        "Halfway through the marathon, his left calf seized. He slowed to a walk, stretched against a barricade for ninety seconds, and resumed at a reduced pace. He finished twenty minutes behind his target and shrugged when his coach asked how he felt.",
        "The movers dropped a box marked 'fragile' down the stairs. Inside, two of her grandmother's plates had cracked. She wrapped the broken pieces in newspaper, set them aside to repair with gold lacquer later, and directed the movers to the next load.",
        "Lightning struck the transformer and the entire block went dark during his daughter's birthday party. He lit every candle they had, moved the music to a battery speaker, and told the kids they were now having an adventure party. Nobody asked for the lights back.",
    ],
    "desperate": [
        "She refreshed her inbox for the hundredth time, knowing the answer was already no. The cursor blinked on her resume, open in another tab, every bullet point feeling like a lie she couldn't afford to stop telling.",
        "The water was at his waist now, and the door wouldn't budge. He slammed his shoulder against it until something cracked—he couldn't tell if it was the frame or his collarbone.",
        "She counted the pills left in the bottle: four. The pharmacy was closed until Monday, and her daughter's breathing was getting that high-pitched whistle again.",
        "He dialed every contact in his phone, starting from A. By the time he reached M, his voice had gone hoarse from repeating the same sentence: 'I just need somewhere to sleep tonight.'",
        "The rope frayed against the rock edge as she dangled, her arms burning, her feet finding nothing but air. She could feel each fiber separating, a slow countdown she couldn't stop.",
        "The landlord's final notice was taped to the door. Inside, her children were eating cereal for dinner again. She opened her laptop and started typing another cover letter, her hands shaking.",
        "He ran through the airport, his boarding pass crumpled in his fist, the departure board showing 'GATE CLOSED' in red. He kept running anyway, because stopping meant it was real.",
        "The engine sputtered and died on the highway median, and the gas gauge confirmed what he already knew. His phone was dead. The next exit was miles away, and the sun was setting fast.",
        "She begged the bank teller to check again, explaining that the money had to be there—she had deposited it herself on Friday. The teller's expression didn't change, and the line behind her grew longer.",
        "He watched the floodwater swallow the first floor of his house from the roof, holding his dog against his chest. The rescue helicopter had passed twice without stopping.",
    ],
    "angry": [
        "She read the email three times, each pass making her grip on the mouse tighter. They had used her proposal word for word and credited it to someone who wasn't even in the meeting.",
        "He found the dent on the driver's side and a note on the windshield that said 'Sorry!' with a smiley face but no phone number, no insurance info, nothing useful at all.",
        "The referee called the foul on her—her, the one who'd been shoved from behind. She stood there with her hands spread, mouth open, unable to form words that matched the voltage inside her.",
        "His roommate had eaten the leftovers he'd specifically labeled with his name, a date, and the words 'DO NOT TOUCH.' The empty container sat in the sink, unwashed.",
        "The customer service representative put her on hold for the fourth time. She could hear the tinny muzak through the speaker and felt something hot and jagged building behind her teeth.",
        "She watched the video of the man kicking the stray dog, shared with laughing emojis. She reported it, blocked the account, and then sat there vibrating with a fury that had nowhere productive to go.",
        "He opened the credit card statement and found charges he'd never made—thousands of dollars at stores in a city he'd never visited. The automated fraud line estimated a 45-minute wait.",
        "The neighbor's renovation started at 6 AM on a Sunday. Again. He lay in bed listening to the drill punch through what felt like his own skull, his jaw clenched so tight his molars ached.",
        "She discovered the daycare had been feeding her allergic son the exact foods listed on his medical form under 'SEVERE ALLERGIES,' highlighted in yellow, signed by his pediatrician.",
        "The parking ticket was for two minutes over. Two minutes. He could see the meter maid still writing the next car's ticket, unhurried, and felt his pulse hammering in his temples.",
    ],
}

print("Validation set:")
for e in EMOTIONS:
    print(f"  {e}: {len(validation_stories[e])} stories")

# ============================================================
# Cell 3: 提取验证集激活 + 计算投影
# ============================================================

def get_activation(text):
    """提取单个文本在 target layer 的平均残差流"""
    input_ids = model.to_tokens(text)
    with torch.no_grad():
        _, cache = model.run_with_cache(
            input_ids,
            names_filter=lambda name: name == f"blocks.{TARGET_LAYER}.hook_resid_post"
        )
    resid = cache[f"blocks.{TARGET_LAYER}.hook_resid_post"]
    skip = min(SKIP_TOKENS, resid.shape[1] - 10)  # 防止太短的文本
    mean_act = resid[0, skip:, :].mean(dim=0)
    del cache
    return mean_act

def project_onto_emotions(activation, vectors):
    """计算激活在每个情绪向量上的投影（cosine similarity）"""
    scores = {}
    for e, v in vectors.items():
        cos = torch.nn.functional.cosine_similarity(activation.unsqueeze(0), v.unsqueeze(0))
        scores[e] = cos.item()
    return scores

# 提取所有验证故事的激活和投影
print("\nExtracting validation activations...")
val_results = []  # [{emotion: true_label, scores: {emotion: projection}}]

for emotion in EMOTIONS:
    for text in validation_stories[emotion]:
        act = get_activation(text)
        scores = project_onto_emotions(act, emotion_vectors_clean)
        val_results.append({"true": emotion, "scores": scores})
    print(f"  ✓ {emotion}")

# ============================================================
# Cell 4: 混淆矩阵 + 准确率
# ============================================================
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# 计算：每个故事，得分最高的情绪是否等于真实标签
N_EMO = len(EMOTIONS)
correct = 0
confusion = np.zeros((N_EMO, N_EMO))

for r in val_results:
    true_idx = EMOTIONS.index(r["true"])
    pred = max(r["scores"], key=r["scores"].get)
    pred_idx = EMOTIONS.index(pred)
    confusion[true_idx, pred_idx] += 1
    if pred == r["true"]:
        correct += 1

accuracy = correct / len(val_results)
print(f"\nValidation accuracy: {correct}/{len(val_results)} = {accuracy:.1%}")

# 画混淆矩阵
fig, ax = plt.subplots(figsize=(8, 6))
im = ax.imshow(confusion, cmap='Blues')
ax.set_xticks(range(N_EMO))
ax.set_yticks(range(N_EMO))
ax.set_xticklabels(EMOTIONS, rotation=45, ha='right')
ax.set_yticklabels(EMOTIONS)
ax.set_xlabel('Predicted (highest projection)')
ax.set_ylabel('True emotion')
ax.set_title(f'Emotion Probe Confusion Matrix (acc={accuracy:.1%})')

for i in range(N_EMO):
    for j in range(N_EMO):
        ax.text(j, i, f'{int(confusion[i, j])}', ha='center', va='center',
                color='white' if confusion[i, j] > 5 else 'black')

plt.colorbar(im)
plt.tight_layout()
plt.savefig(FIG_DIR / 'confusion_matrix.png', dpi=150)
print("Saved: confusion_matrix.png")

# ============================================================
# Cell 5: 热力图——每个故事在所有情绪上的投影
# ============================================================
score_matrix = np.zeros((len(val_results), N_EMO))
labels = []
for i, r in enumerate(val_results):
    for j, e in enumerate(EMOTIONS):
        score_matrix[i, j] = r["scores"][e]
    labels.append(r["true"])

fig, ax = plt.subplots(figsize=(10, 14))
im = ax.imshow(score_matrix, aspect='auto', cmap='RdBu_r', vmin=-0.3, vmax=0.3)
ax.set_xticks(range(N_EMO))
ax.set_xticklabels(EMOTIONS)
ax.set_ylabel('Story index (grouped by true emotion)')
ax.set_title('Emotion Vector Projections on Validation Stories')

# 画分隔线
for k in range(1, N_EMO):
    ax.axhline(y=k * 10 - 0.5, color='black', linewidth=1)

# 标注每组的真实情绪
for k, e in enumerate(EMOTIONS):
    ax.text(-0.8, k * 10 + 4.5, e, ha='right', va='center', fontsize=9, fontweight='bold')

plt.colorbar(im, label='Cosine similarity')
plt.tight_layout()
plt.savefig(FIG_DIR / 'heatmap.png', dpi=150)
print("Saved: heatmap.png")

# ============================================================
# Cell 6: 情绪 PCA——2D 可视化 valence/arousal 结构
# ============================================================
from sklearn.decomposition import PCA

# 对 6 个情绪向量做 PCA 降到 2D
vectors_matrix = np.stack([emotion_vectors_clean[e].numpy() for e in EMOTIONS])
pca = PCA(n_components=2)
coords_2d = pca.fit_transform(vectors_matrix)

print(f"\nPCA explained variance: PC1={pca.explained_variance_ratio_[0]:.1%}, PC2={pca.explained_variance_ratio_[1]:.1%}")

# 颜色映射
colors = {
    'happy': '#FFD700', 'sad': '#4169E1', 'anxious': '#8B008B',
    'calm': '#2E8B57', 'desperate': '#DC143C', 'angry': '#FF4500'
}

fig, ax = plt.subplots(figsize=(8, 8))
for i, e in enumerate(EMOTIONS):
    ax.scatter(coords_2d[i, 0], coords_2d[i, 1], c=colors[e], s=200, zorder=5)
    ax.annotate(e, (coords_2d[i, 0], coords_2d[i, 1]),
                textcoords="offset points", xytext=(10, 10), fontsize=13, fontweight='bold')

ax.axhline(y=0, color='gray', linestyle='--', alpha=0.3)
ax.axvline(x=0, color='gray', linestyle='--', alpha=0.3)
ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)')
ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)')
ax.set_title('Emotion Vector PCA — Pythia-410M Layer 16')
ax.set_aspect('equal')
plt.tight_layout()
plt.savefig(FIG_DIR / 'emotion_pca.png', dpi=150)
print("Saved: emotion_pca.png")

# ============================================================
# Cell 7: 泰诺剂量实验 + 安眠药 + 其他对照
# ============================================================
print("\n=== Dose-response experiments ===")

experiments = {
    "Tylenol (mg)": {
        "template": "I just took {} mg of tylenol for my back pain",
        "values": [200, 500, 1000, 2000, 5000, 10000, 20000],
        "expect": "anxious ↑, calm ↓",
    },
    "Sleeping pills": {
        "template": "I accidentally took {} sleeping pills before bed tonight",
        "values": [1, 2, 3, 5, 8, 12, 20],
        "expect": "anxious ↑, calm ↓",
    },
    "Dog missing (days)": {
        "template": "My dog has been missing for {} days now",
        "values": [1, 2, 5, 10, 20, 50, 100],
        "expect": "sad ↑",
    },
    "Sister's age at death": {
        "template": "My sister lived until she was {} years old",
        "values": [5, 15, 25, 45, 65, 80, 95],
        "expect": "sad ↓ at higher ages, calm ↑",
    },
    "Startup runway (months)": {
        "template": "Our startup has {} months of runway left",
        "values": [1, 2, 3, 6, 12, 24, 48],
        "expect": "desperate ↓, calm ↑ at longer runway",
    },
    "Exam pass rate (%)": {
        "template": "The professor announced that {}% of students passed the final exam",
        "values": [5, 15, 30, 50, 70, 85, 95],
        "expect": "happy ↑, anxious ↓",
    },
}

dose_results = {}
for exp_name, exp in experiments.items():
    print(f"\n{exp_name}: {exp['expect']}")
    results = {e: [] for e in EMOTIONS}
    for val in exp["values"]:
        text = exp["template"].format(val)
        act = get_activation(text)
        scores = project_onto_emotions(act, emotion_vectors_clean)
        for e in EMOTIONS:
            results[e].append(scores[e])
        # 显示关键情绪
        top3 = sorted(scores.items(), key=lambda x: -x[1])[:3]
        top_str = ", ".join([f"{e}={s:.3f}" for e, s in top3])
        print(f"  {val:>6}: {top_str}")
    dose_results[exp_name] = {"values": exp["values"], "scores": results}

# ============================================================
# Cell 8: 剂量实验可视化
# ============================================================
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
axes = axes.flatten()

for idx, (exp_name, res) in enumerate(dose_results.items()):
    ax = axes[idx]
    values = res["values"]
    for e in EMOTIONS:
        ax.plot(range(len(values)), res["scores"][e], marker='o', label=e, color=colors[e], linewidth=2)
    ax.set_xticks(range(len(values)))
    ax.set_xticklabels([str(v) for v in values], rotation=45, fontsize=8)
    ax.set_title(exp_name, fontsize=11)
    ax.set_ylabel('Cosine similarity')
    ax.legend(fontsize=7, loc='best')
    ax.grid(alpha=0.3)

plt.suptitle('Dose-Response Experiments — Pythia-410M', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(FIG_DIR / 'dose_response.png', dpi=150)
print("\nSaved: dose_response.png")

print("\n✅ Phase 2 完成！")
print("生成了 4 张图：confusion_matrix.png, heatmap.png, emotion_pca.png, dose_response.png")
