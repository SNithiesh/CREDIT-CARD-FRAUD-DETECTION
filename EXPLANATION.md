# How This Project Works — Like You're 5 Years Old

---

## The Big Question

Imagine you have a piggy bank. Every day, someone takes money from it.
Most days it's YOU — totally fine.
But sometimes a STRANGER sneaks in and takes money — that's fraud!

Our job: teach a computer to tell the difference between YOU and the STRANGER.

---

## Step 1 — Loading the Data

We gave the computer a giant list of 1.3 million transactions.
Each row says things like:
- How much money was spent
- Where it was spent
- What time it happened
- Who the card belongs to

Think of it like a notebook with 1.3 million rows, each describing one purchase.

---

## Step 2 — Cleaning the Data

Before teaching the computer, we clean up the notebook.

- Remove duplicate rows (same page written twice — throw one away)
- Check nothing important is blank (a row with no amount is useless)
- Fix the dates so the computer understands them as actual dates, not just text

---

## Step 3 — Exploratory Data Analysis (Looking Around)

Before building anything, we just LOOK at the data and draw pictures.

We found:
- Only 0.58% of transactions are fraud — out of 1000 purchases, only 6 are stolen
- Fraud transactions tend to be for BIGGER amounts than normal ones
- Late night purchases (midnight to 4am) are more suspicious
- Online shopping categories have higher fraud rates

This is like a detective looking for clues before making an arrest.

---

## Step 4 — Feature Engineering (Making New Clues)

The raw data has some columns the computer can't use directly (like dates as text).
So we CREATE new, smarter clues from the existing ones.

### Hour of the day
```
"2019-01-01 02:30:00"  →  hour = 2
```
A purchase at 2am is more suspicious than one at 2pm.

### Customer Age
```
age = transaction year - birth year
```
Simple subtraction. A 25-year-old buying something is different from a 70-year-old.

### Geographic Distance
This is the most interesting one. We measure how far the customer is from the shop.

```
distance = square root of:
  (customer latitude - shop latitude)²
  +
(customer longitude - shop longitude)²
```

Imagine drawing a straight line on a map between your home and the shop.
If that line is VERY long — like you're in New York but the shop is in California — that's suspicious.

This is called the **Euclidean distance formula** — the same thing you learned in school as "the shortest path between two points."

### Encoding Words as Numbers
Computers only understand numbers, not words.
So we convert:
- Gender: Female = 0, Male = 1
- Category: "grocery" = 3, "shopping_net" = 9, etc.
- State: "CA" = 5, "NY" = 28, etc.

### Scaling (Making Everything the Same Size)
Imagine comparing the height of a person (170 cm) with their age (25 years).
170 is much bigger than 25, but that doesn't mean height is more important.

We use **StandardScaler** to bring everything to the same scale:
```
scaled value = (original value - average) / standard deviation
```

After scaling, most values fall between -3 and +3.
This helps Logistic Regression work properly.

---

## Step 5 — Training the Models (Teaching the Computer)

We used 3 different "teachers" — each with a different style of learning.

---

### Teacher 1: Logistic Regression

This teacher draws a STRAIGHT LINE to separate fraud from not-fraud.

Imagine plotting all transactions on a graph.
Logistic Regression tries to find the best straight line that puts fraud on one side and legitimate on the other.

Mathematically it calculates a probability:
```
P(fraud) = 1 / (1 + e^-(w1*amount + w2*distance + w3*hour + ...))
```

If P(fraud) > 0.5 → predict fraud
If P(fraud) < 0.5 → predict legitimate

The `e` here is Euler's number (≈2.718) — it's used to squish any number into a range between 0 and 1, which works perfectly for probabilities.

---

### Teacher 2: Decision Tree

This teacher asks YES/NO questions, like a game of 20 questions.

```
Is amount > $500?
├── YES → Is it past midnight?
│         ├── YES → FRAUD
│         └── NO  → Legitimate
└── NO  → Legitimate
```

It keeps splitting the data into smaller and smaller groups until it can make a decision.
We limited it to 10 levels deep (max_depth=10) so it doesn't get too complicated and start memorizing instead of learning.

---

### Teacher 3: Random Forest

This is 100 Decision Trees working together and voting.

Imagine asking 100 different detectives to look at the same case.
Each detective looks at slightly different clues (random subset of features).
Then they all vote — if 70 out of 100 say "FRAUD", the answer is fraud.

This is called an **ensemble method** — many weak learners together make one strong learner.

It's the best model here because:
- It handles the messy, non-linear patterns in fraud data
- Voting reduces mistakes that any single tree would make

---

## Step 6 — Handling the Imbalance Problem

Remember — only 0.58% of transactions are fraud.

If we just trained normally, the computer would learn:
"Just say NOT FRAUD every time — I'll be right 99.4% of the time!"

That's useless. It would miss every single fraud.

So we used `class_weight='balanced'`.

This tells the computer:
"Even though fraud is rare, treat each fraud example as if it's worth 172x more than a normal example."

```
weight for fraud = total transactions / (2 × number of fraud cases)
                 = 1,296,675 / (2 × 7,506)
                 ≈ 86
```

So the computer pays much more attention to the rare fraud cases.

---

## Step 7 — Measuring How Good the Models Are

We can't just use accuracy (% correct) because of the imbalance problem above.
Instead we use 4 measures:

### Precision — "When you cry wolf, are you right?"
```
Precision = True Frauds Caught / All Transactions Flagged as Fraud
```
If you flag 100 transactions as fraud and 90 really are fraud → Precision = 90%

### Recall — "How many wolves did you catch?"
```
Recall = True Frauds Caught / All Actual Frauds
```
If there are 100 real frauds and you caught 80 → Recall = 80%

### F1 Score — "Balance between the two"
```
F1 = 2 × (Precision × Recall) / (Precision + Recall)
```
This is the harmonic mean — it punishes you if either precision OR recall is very low.

### ROC-AUC — "Overall ability to separate fraud from legitimate"
Imagine sorting all transactions from "most likely fraud" to "least likely fraud".
ROC-AUC measures how well the model separates the two groups.

- 0.5 = random guessing (useless)
- 1.0 = perfect separation
- Our Random Forest gets ~0.95+ = very good

---

## The Confusion Matrix — A Report Card

```
                  Predicted: Legit    Predicted: Fraud
Actual: Legit  |  True Negative (TN)  | False Positive (FP) |
Actual: Fraud  |  False Negative (FN) | True Positive (TP)  |
```

- True Negative: Correctly said "not fraud" ✅
- True Positive: Correctly caught fraud ✅
- False Positive: Wrongly accused a legit transaction (annoying for customer) ❌
- False Negative: Missed a real fraud (costly for the bank) ❌

In fraud detection, False Negatives are the worst — missing real fraud costs money.

---

## Final Results (What the Computer Learned)

| Model | What it does well | Weakness |
|-------|-------------------|----------|
| Logistic Regression | Fast, simple, explainable | Misses complex patterns |
| Decision Tree | Easy to understand the rules | Can overfit |
| Random Forest | Best accuracy, handles complexity | Slower, harder to explain |

Top features the models found most useful:
1. Transaction amount — big purchases are more suspicious
2. Geographic distance — far from home = suspicious
3. Hour of day — late night = suspicious
4. Merchant category — online shopping = higher risk
5. Customer age — certain age groups targeted more

---

## Summary in One Sentence

We taught a computer to spot suspicious credit card transactions by showing it 1.3 million examples, creating smart clues from the raw data using math, and training 3 different models to vote on whether each transaction looks like fraud — then measuring how well they did using proper fraud-specific metrics.
