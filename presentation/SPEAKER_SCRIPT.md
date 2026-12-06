# Speaker Script: Real Planet or Cosmic Impostor?

**Target length:** about 9 minutes, plus questions (the class asks for 5 to 10 minutes).
**Tip:** Don't read this word for word. Learn the bullet points and say them in your own words. Anything in [brackets] is for you to fill in or do.

---

## Before you present

- [ ] Open a terminal in the project folder and run `python demo/vet_signal.py --tour` once. The first run trains and saves the model, so it's slower. After that it starts fast.
- [ ] Leave that terminal open, with the font made bigger so the room can read it.
- [ ] Have slide 13 (the demo slide) ready as a backup in case the live demo fails.
- [ ] Fill in the Figshare DOI on the last slide once you have it. (The GitHub link is already there.)
- [ ] Practice once with a timer. If you're over 10 minutes, see "If you're short on time" at the bottom.

---

## Slide 1: Title (about 15 sec)

- "Hi, I'm Spencer. My project is called *Real Planet or Cosmic Impostor?*"
- "I used real NASA data from the Kepler space telescope and machine learning to figure out which planet signals are real and which ones are fakes."

## Slide 2: The problem (about 40 sec)

- [Say why you picked this topic, in one sentence. Example: "I've always been into space, and I wanted a project with real NASA data." Use your real reason.]
- "Kepler found planets with the **transit method**. When a planet passes in front of its star, the star gets a tiny bit dimmer, like in this sketch."
- "Kepler flagged about 9,500 of these repeating dips. The problem is that a lot of them aren't planets. Two stars eclipsing each other, a background star, or spacecraft noise can make the same kind of dip."
- "Checking each one with other telescopes takes a lot of time, so I wanted to see if a model could help rank which signals look real."

## Slide 3: Research question and hypothesis (about 35 sec)

- "My question was: using only the measurements in NASA's table, how well can a model tell confirmed planets from false positives, compared with just guessing 'false positive' every time?"
- "My hypothesis was that tree-based models would beat logistic regression, and that planet radius and transit depth would be the biggest giveaways, because eclipsing stars are much bigger than planets."
- "I had three goals: compare models, figure out what the best model relies on, and use it on signals that haven't been confirmed yet."

## Slide 4: The data (about 35 sec)

- "My data is the Kepler Objects of Interest table from the **NASA Exoplanet Archive**. I downloaded it on December 5th."
- "It has 9,564 signals. 2,748 are confirmed planets, 4,839 are false positives, and 1,977 are still candidates."
- "I trained only on the confirmed planets and false positives, because those have a known answer. I saved the candidates for the end."
- "There were no duplicate rows. About 4% of rows were missing their measurements, so I filled those gaps with the median."

## Slide 5: Exploring the data (about 35 sec)

- "Before building any models, I compared the two groups. Blue is confirmed planets, orange is false positives."
- Point at the radius chart: "A lot of false positives are way too big to be planets, 20 to over 100 times Earth's size. Those are really stars."
- "Their dips are deeper, and many of them only graze the edge of the star. That's the impact parameter above 1."
- "So I knew the groups really were different, and a model should be able to learn that."

## Slide 6: How I built the models (about 45 sec)

- "First I cleaned the data. Then I put the skewed columns on a log scale and made two new features: how deep the dip *should* be for that planet and star compared with how deep it really is, and signal-to-noise per transit."
- "I split the data 80/20, but **by star**. Some stars have more than one signal, and I didn't want the same star in both training and test, because that would be like seeing the test answers early."
- "I trained six models with five-fold cross-validation and picked the one with the best validation F1."
- "I also left out NASA's vetting flags, because they were used to make the labels. I'll come back to that."
- "My main metric is **F1**, because only 37% of the signals are planets, so accuracy alone can be misleading."

## Slide 7: Comparing the models (about 45 sec)

- "Here are all six models. The baseline just says 'false positive' every time. It gets 63% accuracy, but its F1 is zero because it never finds a planet."
- "Gradient boosting had the best validation F1, 0.908, so I picked it. On the test set it got an F1 of 0.892 and 92% accuracy."
- "One thing I noticed: its training F1 is a perfect 1.0. That means it memorizes some of the training data. But its validation and test scores are close to each other, so it still works on stars it has never seen."
- "Random forest was almost as good, and logistic regression was a lot worse, which supports my hypothesis."

## Slide 8: Confusion matrix (about 35 sec)

- "The confusion matrix shows what kinds of mistakes the model makes."
- "Out of 1,521 test signals, gradient boosting missed 54 real planets, which are false negatives, and called 68 fake signals planets, which are false positives."
- "Logistic regression made 149 and 152 of those mistakes, so more than twice as many."
- "The ROC curves on the right show the same thing. The closer a curve is to the top-left corner, the better."

## Slide 9: Which mistake matters more? (about 45 sec)

- "So which mistake is worse? A false negative means we lose a real planet, and nobody may ever look at it again. A false positive means astronomers waste telescope time on a fake."
- "The threshold controls that trade-off. I tested different thresholds using cross-validation on the training data, not the test set."
- "F1 stayed the same, 0.908, from 0.3 to 0.5, so I kept the default of 0.5."
- "But if a project cared most about not losing planets, it could lower the threshold to 0.3. That saves 61 more real planets, but adds 70 more false alarms."

## Slide 10: Which measurements matter most? (about 45 sec)

- "I wanted to know *why* the model decides what it does."
- Left chart: "This is permutation importance. I shuffled one feature at a time and measured how much the model got worse. Planet radius matters most, then transit duration, signal-to-noise and depth."
- Right chart: "These are the logistic regression coefficients. Blue bars push toward 'planet' and orange bars push toward 'false positive'. A strong signal points to planet. A big radius and a deep dip point to false positive."
- "These are the same things astronomers check by hand, so the model isn't using some weird shortcut."

## Slide 11: Data leakage (about 40 sec)

- "This was my favorite part of the project."
- "NASA's table has four 'vetting flags' from their own checking software. If I give those to the model, accuracy jumps to 99.7%."
- "That sounds amazing, but those flags were used to *decide* the labels. So the model would basically be copying NASA's answer key."
- "That's why I left them out. My honest number is 92%. The lesson for me was: always ask where a column came from before you train on it."

## Slide 12: The unconfirmed signals (about 40 sec)

- "Finally, I used my model on the 1,977 signals that are still unconfirmed."
- "It gives 280 of them a score of 0.9 or higher, so they look like strong planets."
- "Two stand out because they're small and roughly Earth temperature: K03034.01 and K05276.01. Those could be worth following up."
- "But I have to be careful with the low scores. These signals are much weaker than the confirmed planets, so a low score might just mean the signal is weak, not that it's definitely fake."

## Slide 13: Demo (about 1 min 15 sec)

- "Now I'll show the demo." [Switch to the terminal and run `python demo/vet_signal.py --tour`. Press Enter between signals.]
- First signal: "This is Kepler-227 b, a confirmed planet. The model gives it 0.985. That's a strong planet."
- Second signal: "This one, K00742.01, says the planet is 150 times Earth's size, and it grazes the star. The model gives it 0.000, and NASA also says it's a false positive."
- Third signal: "This one is still unconfirmed, but the model gives it 0.995. It's one of the small, temperate candidates."
- Optional, if you have time: run `python demo/vet_signal.py --manual prad=25 depth=40000 impact=1.2` and say: "Here I made up a signal that's huge and very deep. The model says it's a false positive."
- If the demo breaks: go back to the slide and say "Here's the output from when I ran it earlier," then explain the K00742.01 example on the slide.

## Slide 14: Conclusions (about 35 sec)

- "So, to sum up. Machine learning can tell real planets from false positives pretty well, using only physical measurements: 0.892 F1 and 92% accuracy on stars the model never saw."
- "My hypothesis was mostly right. Tree models won by a lot, and planet radius was the most important feature. Transit depth mattered, but less than I expected. It came 4th."
- "The model learned real physics, and it found some interesting unconfirmed candidates."

## Slide 15: Limitations and next steps (about 35 sec)

- "There are some limitations. Confirmed planets are the easiest ones to confirm, so the labels are biased toward strong signals."
- "I only used summary numbers, not the actual brightness data over time, which are called light curves."
- "And the model overfits a bit, and I didn't tune its settings."
- "Next, I'd like to train a neural network on the real light curves, like Shallue and Vanderburg did in 2018, correct for the bias, and try the model on data from TESS, NASA's newer telescope."

## Slide 16: What I learned (about 30 sec)

- "The biggest thing I learned is to check where every column comes from, because leakage can make a model look way better than it is."
- "I also learned to split connected data carefully, not to trust accuracy by itself, and to always compare training, validation and test scores."
- [Add one thing in your own words: what was hardest for you, or what surprised you most.]

## Slide 17: Thank you (about 10 sec)

- "Thanks for listening! My paper, code and data are linked here. I'm happy to answer questions, or run the demo on any signal you want."

---

## Likely questions and how to answer

**What does your confusion matrix tell you?**
Out of 1,521 test signals, the model got 894 false positives and 505 planets right. It missed 54 real planets (false negatives) and wrongly called 68 false positives planets. So it makes about as many of each kind of mistake.

**Which mistake matters more?**
It depends on the goal. If you're searching for planets, a false negative is worse because a real planet gets thrown away. If telescope time is very limited, false positives cost more. In this project I treated them about equally and used F1.

**How could you reduce false negatives or false positives?**
Change the threshold. Lowering it to 0.3 cuts missed planets from 185 to 124 (in cross-validation) but adds false alarms. Raising it to 0.7 cuts false alarms from 223 to 164 but misses more planets. Better data, like light curves, would reduce both.

**What threshold did you choose, and why?**
0.5. F1 was the same (0.908) from 0.3 to 0.5, so there was no reason to move it. I picked it with cross-validation on the training set, so the test set stayed untouched.

**Why F1 and not just accuracy?**
Only 37% of the signals are planets. A model that always says "false positive" already gets 63% accuracy and finds zero planets. F1 only goes up if the model actually finds planets without too many false alarms.

**Why did you split by star?**
Some stars have several signals. If one signal from a star is in training and another is in testing, the model can recognize the star instead of learning the physics, and the score looks better than it really is.

**Your training F1 is 1.000. Isn't that overfitting?**
Yes, partly. Gradient boosting memorizes the training data. But validation F1 (0.908) and test F1 (0.892) are close, so it still generalizes. Tuning the model, for example with fewer or shallower trees, could reduce the gap.

**What does a logistic regression coefficient mean?**
Each feature was standardized first. A positive coefficient pushes the prediction toward "planet" and a negative one toward "false positive", and a bigger size means a bigger effect. For example, signal-to-noise had +4.9 and planet radius had -2.6.

**What is permutation importance?**
I shuffle one column so it becomes random, and see how much the model's score drops. A big drop means the model really depends on that feature. Planet radius had the biggest drop.

**What is data leakage?**
When the model gets information it wouldn't really have, often something that comes from the answer itself. NASA's vetting flags were used to decide the labels, so using them would be cheating. With them, accuracy jumps to 99.7%.

**Why didn't you use deep learning?**
My data is a table of 15 numbers per signal, and the course's simpler models already did well. Deep learning makes more sense on raw light curves, which is my next step.

**Are the two Earth-temperature candidates real planets?**
I can't say that. My model only says they look like the confirmed planets in the training data. They would need follow-up observations to be confirmed.

**Why do your candidate scores not match NASA's own score?**
They only agree loosely (rank correlation 0.31). The unconfirmed signals are much weaker than the training data, so the model is less sure about them, and NASA's score uses extra checks that aren't in my inputs.

**What is the impact parameter?**
It says where the object crosses the star. 0 means right through the middle. Above 1 means it only clips the edge, which is common for eclipsing binary stars.

**Did you use AI tools?**
Answer honestly, the same way as the AI-use disclosure in your paper and README. The course requires that disclosure, and says not to submit code or claims you can't explain, so be ready to explain any part of the notebook.

---

## If you're short on time

- Make slide 5 (exploring the data) one sentence: "False positives are too big and too deep to be planets."
- On slide 10, talk about the left chart only.
- In the demo, show only the first two signals.
