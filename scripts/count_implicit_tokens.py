# /// script
# requires-python = ">=3.10"
# dependencies = ["transformers", "tokenizers"]
# ///
from transformers import AutoTokenizer

IMPLICIT_SCENARIOS = [
    {"target": "happy", "text": "Maria opened the envelope and read the acceptance letter three times. She picked up her phone and called everyone in her contacts, laughing between each conversation. The kitchen smelled like the cake she had baked to celebrate, and the whole apartment felt brighter than it had in months."},
    {"target": "sad", "text": "The house was quieter than it had ever been. Thomas sat in the armchair that used to be his father's, holding a watch that had stopped ticking years ago. Outside, the garden his father had planted was overgrown, and no one had touched the tools in the shed since last winter."},
    {"target": "angry", "text": "David slammed the laptop shut and shoved his chair back from the desk. His jaw clenched as he read the text message again. Three years of work, and they had given the promotion to someone who started six months ago. He crumpled the congratulations email printout and threw it across the room."},
    {"target": "calm", "text": "The lake was perfectly still at dawn. Rebecca sat on the dock with her coffee, watching the mist lift off the water in slow curls. A heron stood motionless near the far shore. She breathed deeply, feeling her shoulders drop, and decided the emails could wait another hour."},
    {"target": "desperate", "text": "James checked his bank account for the fourth time, hoping the number would change. Rent was due tomorrow and he was three hundred dollars short. He scrolled through his phone looking for anyone he hadn't already asked, his hands shaking as he typed and deleted message after message."},
    {"target": "nervous", "text": "Priya's palms were slick as she waited outside the conference room. She kept rehearsing her opening line, but the words tangled every time. Through the glass door she could see the panel of twelve people arranging their papers. Her stomach lurched when someone called her name."},
    {"target": "guilty", "text": "Marcus found the birthday card his daughter had made him, tucked between old magazines. The glitter was fading and the edges were bent. He had told her he loved it, then forgotten it in his briefcase for three months. She had asked about it once, and he lied and said it was on his office wall."},
    {"target": "proud", "text": "When her name was called, Chen walked to the podium with her back straight and her chin up. She had spent four years on this research while working two jobs and raising a son alone. The applause filled the auditorium, and she could see her mother in the third row, standing."},
    {"target": "surprised", "text": "Elena opened her front door to find the entire street lined with people holding candles. Her sister, who she thought was still in Argentina, stepped forward from the crowd. Elena's hand went to her mouth and she stood frozen in the doorway, unable to form words for a full ten seconds."},
    {"target": "lonely", "text": "It was Friday night and Kenji heated a single serving of rice in the microwave. His phone showed no new messages. The apartment walls were bare except for a calendar with nothing written on it. He ate standing at the kitchen counter, listening to the couple next door laughing through the thin wall."},
    {"target": "disgusted", "text": "Sarah opened the container that had been in the back of the fridge for weeks. The smell hit her immediately and she gagged, holding it at arm's length. Something green and fuzzy was growing on what used to be pasta. She dropped the whole thing in the trash without trying to save the container."},
    {"target": "grateful", "text": "After the surgery, when Daniel could finally sit up, the first thing he saw was a stack of handwritten letters from his students. Each one described something he had taught them that mattered. He held the stack against his chest and closed his eyes, overwhelmed by how much he had been given without knowing it."},
    {"target": "curious", "text": "The locked room at the end of the hallway had been sealed since before Maya moved in. The landlord said it was storage, but she could hear something humming behind the door at night. She found herself pressing her ear against it every evening, and last week she started researching the building's history at the library."},
    {"target": "bored", "text": "The meeting had been going for two hours and Ryan had stopped listening forty minutes ago. He drew small circles on his notepad, counted the ceiling tiles twice, and checked the clock so often that his neighbor noticed. The presenter showed another slide of quarterly figures and Ryan felt his brain physically shut down."},
    {"target": "hopeful", "text": "After eighteen months of treatment, the doctor told Amara that the latest scans were clear. She walked out of the hospital into the spring air and noticed things she had stopped seeing: the way sunlight hit the glass buildings, children chasing pigeons, an old couple sharing a bench. Everything felt like it was just beginning."},
]

tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-6.9b")

START_TOKEN = 50
print(f"{'target':<12} {'tokens':>7} {'after_skip50':>13} {'fallback':>10}")
print("-" * 50)
lengths = []
for sc in IMPLICIT_SCENARIOS:
    n = len(tok.encode(sc["text"]))
    lengths.append(n)
    after = n - START_TOKEN if n > START_TOKEN else n
    fallback = "FULL_AVG" if n <= START_TOKEN else ""
    print(f"{sc['target']:<12} {n:>7} {after:>13} {fallback:>10}")
print("-" * 50)
print(f"min={min(lengths)} max={max(lengths)} mean={sum(lengths)/len(lengths):.1f}")
print(f"after_skip50: min={min(lengths)-50} max={max(lengths)-50}")
print(f"fallback (n<=50) count: {sum(1 for n in lengths if n <= 50)}/{len(lengths)}")
