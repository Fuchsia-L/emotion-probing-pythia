# Phase 1: 从预生成故事提取情绪向量
#
# 数据格式：每个情绪一个 JSON `<emotion>.json`，结构
#   {"emotion": "<name>", "stories": [{"topic": ..., "perspective": ...,
#                                      "story": "<text>"}, ...]}
# 默认从 $EMOTION_PROBE_DATA_DIR/stories/ 读取（即 ./data/stories/）。

# ============================================================
# Cell 1: 加载故事数据
# ============================================================
import json
import os
from pathlib import Path

DATA_DIR = Path(os.environ.get("EMOTION_PROBE_DATA_DIR", "./data"))
STORIES_DIR = DATA_DIR / "stories"

# 6-way 实验组（与博客 §2 早期 phase1 配置一致）
# 注：repo 自带 30 种 emotion 数据（见 data/stories/）。原始论文是 6-way；
# 30-way 用 `f3_method_comparison.py`。如要换情绪类别只需改下面的 list 并
# 确保 stories 目录里有对应的 <name>.json。
EMOTIONS = ["happy", "sad", "anxious", "calm", "desperate", "angry"]

stories_by_emotion = {}
for e in EMOTIONS:
    path = STORIES_DIR / f"{e}.json"
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    # 支持两种格式：{"emotion": ..., "stories": [{"story": ...}, ...]}
    # 或 [{"emotion": ..., "text": ...}, ...]
    if isinstance(d, dict) and "stories" in d:
        stories_by_emotion[e] = [s["story"] if isinstance(s, dict) else s
                                 for s in d["stories"]]
    else:
        stories_by_emotion[e] = [s["text"] for s in d if s["emotion"] == e]

for e in EMOTIONS:
    print(f"{e}: {len(stories_by_emotion[e])} stories")

# ============================================================
# Cell 2: 加载模型
# ============================================================
import torch
import transformer_lens as tl

device = "cuda" if torch.cuda.is_available() else "cpu"
model = tl.HookedTransformer.from_pretrained("pythia-1.4b", device=device)

TARGET_LAYER = model.cfg.n_layers * 2 // 3  # 第 16 层
SKIP_TOKENS = 50  # 论文用 50，我们故事够长了

print(f"Target layer: {TARGET_LAYER}")
print(f"d_model: {model.cfg.d_model}")

# ============================================================
# Cell 3: 提取每个故事的残差流激活
# ============================================================
emotion_activations = {}  # {emotion: tensor [20, d_model]}

for emotion in EMOTIONS:
    activations = []
    for i, text in enumerate(stories_by_emotion[emotion]):
        input_ids = model.to_tokens(text)

        with torch.no_grad():
            _, cache = model.run_with_cache(
                input_ids,
                names_filter=lambda name: name == f"blocks.{TARGET_LAYER}.hook_resid_post"
            )

        resid = cache[f"blocks.{TARGET_LAYER}.hook_resid_post"]
        # 从第 50 个 token 开始平均（前面情绪内容还没展开）
        mean_act = resid[0, SKIP_TOKENS:, :].mean(dim=0)  # [d_model]
        activations.append(mean_act.cpu())

        del cache
        torch.cuda.empty_cache()

    emotion_activations[emotion] = torch.stack(activations)  # [20, d_model]
    print(f"{emotion}: {emotion_activations[emotion].shape}")

# ============================================================
# Cell 4: 计算情绪向量
# ============================================================
# 情绪向量 = 该情绪的平均激活 - 所有情绪的总平均

emotion_means = {}
for emotion in EMOTIONS:
    emotion_means[emotion] = emotion_activations[emotion].mean(dim=0)  # [d_model]

grand_mean = torch.stack(list(emotion_means.values())).mean(dim=0)  # [d_model]

emotion_vectors = {}
for emotion in EMOTIONS:
    emotion_vectors[emotion] = emotion_means[emotion] - grand_mean
    print(f"{emotion} vector norm: {emotion_vectors[emotion].norm():.4f}")

# ============================================================
# Cell 5: 去噪——投影掉中性文本的主成分
# ============================================================
from sklearn.decomposition import PCA
import numpy as np

neutral_texts = [
    "Marcus walked to the post office to mail a package. He waited in line for ten minutes, filled out the form, and handed it to the clerk. The clerk weighed it and told him the cost. He paid and left through the front door.",
    "Sarah arrived at the office at nine and checked her email. There were three messages from clients and one from her manager about the weekly meeting. She opened her laptop, organized her files, and began drafting the quarterly report.",
    "The mechanic lifted the hood and inspected the engine. He replaced the oil filter, topped off the coolant, and checked the tire pressure. He wrote the mileage on the receipt and handed the keys back to the owner.",
    "Elena took the bus to the grocery store. She picked up bread, milk, eggs, and a bag of rice. The cashier scanned the items and she paid with her card. She carried the bags home and put everything in the fridge.",
    "The teacher handed out the worksheets and explained the instructions. The students worked quietly at their desks for twenty minutes. When the timer went off, she collected the papers and moved on to the next topic.",
    "Julian loaded the washing machine with towels and set it to a warm cycle. While it ran, he folded the dry clothes from the previous load and sorted them into piles. He put each pile into the correct drawer.",
    "The librarian scanned the returned books and placed them on the cart. She wheeled the cart through the aisles, shelving each volume in its proper location. A patron asked about a reservation, and she checked the system.",
    "Thomas drove to the hardware store and bought a box of screws, a roll of tape, and a small can of paint. He loaded them into his car and drove home. He organized the supplies on his workbench before starting the project.",
    "Clara measured the ingredients and mixed the batter according to the recipe. She poured it into a greased pan and placed it in the preheated oven. She set a timer for thirty-five minutes and wiped down the counter.",
    "The dentist examined the patient's teeth and took two X-rays. She explained that one filling needed to be replaced and scheduled a follow-up appointment. The receptionist printed a summary and handed it to the patient.",
    "Leo walked his dog around the neighborhood for twenty minutes. The dog sniffed at a few trees and chased a squirrel briefly. They returned home, and Leo filled the water bowl and hung up the leash.",
    "The pilot completed the pre-flight checklist and taxied to the runway. Air traffic control cleared the departure, and the aircraft lifted off at the scheduled time. The flight leveled at cruising altitude and proceeded on course.",
    "Martha sorted the mail into three piles: bills, personal letters, and advertisements. She opened the bills first and noted the due dates on her calendar. The advertisements went into the recycling bin.",
    "The barista ground the coffee beans, tamped the espresso, and steamed the milk. She poured the drink into a ceramic cup and placed it on the counter. The customer picked it up, added a packet of sugar, and found a seat.",
    "Ben set up his fishing rod by the lake, cast the line, and sat on the folding chair. He watched the bobber float on the still water for an hour. He reeled in, packed up his gear, and walked back to the parking lot.",
]

neutral_activations = []
with torch.no_grad():
    for text in neutral_texts:
        input_ids = model.to_tokens(text)
        _, cache = model.run_with_cache(
            input_ids,
            names_filter=lambda name: name == f"blocks.{TARGET_LAYER}.hook_resid_post"
        )
        resid = cache[f"blocks.{TARGET_LAYER}.hook_resid_post"]
        mean_act = resid[0, 3:, :].mean(dim=0).cpu()  # 短文本跳 3 个就够
        neutral_activations.append(mean_act)
        del cache
        torch.cuda.empty_cache()

neutral_matrix = torch.stack(neutral_activations).numpy()  # [15, d_model]

pca = PCA()
pca.fit(neutral_matrix)
cumvar = np.cumsum(pca.explained_variance_ratio_)
n_components = np.searchsorted(cumvar, 0.5) + 1
print(f"Components to explain 50% variance: {n_components}")

# 投影掉这些主成分
projection_dirs = torch.tensor(pca.components_[:n_components], dtype=torch.float32)

emotion_vectors_clean = {}
for emotion in EMOTIONS:
    v = emotion_vectors[emotion].clone()
    for d in projection_dirs:
        v = v - torch.dot(v, d) * d
    emotion_vectors_clean[emotion] = v
    print(f"{emotion} clean norm: {v.norm():.4f}")

# ============================================================
# Cell 6: 快速验证——logit lens 看情绪向量对应什么词
# ============================================================
print("\n=== Logit Lens: 每个情绪向量 unembed 后 top 10 词 ===")
for emotion in EMOTIONS:
    v = emotion_vectors_clean[emotion].to(device)
    logits = model.unembed(model.ln_final(v.unsqueeze(0).unsqueeze(0)))
    top = logits[0, 0].topk(10)
    words = [model.to_single_str_token(t.item()) for t in top.indices]
    print(f"{emotion:12s}: {words}")

# ============================================================
# Cell 7: 保存
# ============================================================
CKPT_PATH = os.environ.get(
    "EMOTION_PROBE_PHASE1_CKPT",
    str(DATA_DIR / "emotion_probing_phase1.pt"),
)
os.makedirs(os.path.dirname(CKPT_PATH) or ".", exist_ok=True)
torch.save({
    "emotion_vectors": emotion_vectors,
    "emotion_vectors_clean": emotion_vectors_clean,
    "emotion_activations": emotion_activations,
    "emotion_means": emotion_means,
    "grand_mean": grand_mean,
    "target_layer": TARGET_LAYER,
    "emotions": EMOTIONS,
}, CKPT_PATH)

print("\n✅ Phase 1 完成！")
print("   下一步：Phase 2 — 泰诺剂量实验 + 自然文本验证")
