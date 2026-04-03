```table-of-contents
```

**Date:** 2026-02-13
**Tags:** #ProfBrown #AI

---

## Residual reward learning

prior work has looked at residual policy learning https://arxiv.org/abs/1812.06298, but I don't know if anyone has done residual reward learning)

## Combining rewards from human feedback with a ground truth RL reward to do better at hard RL tasks.

* (There is this prior work on combining a reward learned from demos with a sparse task reward https://arxiv.org/pdf/1802.09564. They seem to have some nice references on older work on reward shaping. You can go on google scholar and search among papers that cite this paper to see if there has been more recent work).
  * Notes
    * **Problems with existing methods**
      * There are few methods where they have used model free methods but due to sample inefficiency there hasnt been much progress
      * There are lot of dificulties in managing the state information and trying to come up with a reward function for it
      * Due to difficulty of suitable reward functions for highly complex tasks with continuous action space
    * **Key insights**
      * Reduce the difficulty of exploration in counties domains by leveraging a handful of human demonstrations
      * leverage several new techniques that exploit privilege and task specific information during training only which can accelerate and stabilize the leaning policies in multi stage tasks
      * Improve generalization by increasing diversity of samples
    * **Methodology**
      * They combine imitation learning with reinforcement learning based on **generative adversarial imitation learning**
      * They take in the a different combination of states along with to initialize the episodes so that they can learn about later stages of the task earlier in training , facilitating the solving of long tasks.
    * Model
      * They have a "deep visuomotor policy" encoding the pixel observation with a convolution network and a MLP
      * These features are passed to a LSTM layer
    * About GAIL
      * GAIl has 2 networks - a policy network
        * policy : S -> A
        * discrimunator network
          * S * A -> [0,1]
      * ![[Pasted image 20260213102733.png]]
      * GAIl was presented in combination with TRPO
    * Reward shaping  - Hybrid IL / RL reward
      * 3 stages - block stacking , raeching lifing and stacking
      * Reward change only occurs when the task transitss from one stage to another
      * They create a multi stage reward easier than handcrafting a dense shaping reward
      * ![[Pasted image 20260213104219.png]]
      * Basically here you can set lamba to either 0 or 1 which reduces it to standard RL or GAIL setups
    * initiating the RL learning process from different start state distribution helped to speed up the reward learning
    * The Shift to PPO (Algorithm Details)
      * While you correctly noted that GAIL was originally combined with TRPO, this paper actually uses Proximal Policy Optimization (PPO) for the policy gradient updates. They chose PPO because it relies only on first-order gradients, making it much simpler and more scalable for their distributed 256-CPU worker setup.
      * Exploiting Privileged Information (Beyond Curriculum)
        You correctly noted that they use demonstration states for curriculum initialization. However, the paper introduces three additional techniques that exploit the simulator's perfect state information during training:
        * Learning Value Functions from States: Instead of forcing the value network $V_{\phi}$ to learn from raw pixels, they feed it the true physical states (positions/velocities) from the simulator to stabilize training.
        * Object-Centric Discriminator: They "hide" the robot arm's state from the GAIL discriminator, forcing it to only look at object-centric features. This prevents the discriminator from fixating on irrelevant arm movements.
        * State Prediction Auxiliary Tasks: They add an auxiliary layer to the CNN to predict the 3D coordinates of objects, which speeds up the visual learning process.
    * Sim2Real Transfer (The Final Goal)
      * Your notes focus entirely on the simulation training, but the ultimate contribution of the paper is taking this simulated policy and deploying it on a real Kinova Jaco robot arm zero-shot (without additional real-world training).
      * They achieved this using domain randomization (randomizing camera poses, lighting, background colors, and friction in the simulator).
      * They also utilized Action Dropping, where they randomly dropped 50% of the agent's actions during fine-tuning to train the network to handle real-world hardware latency.
* An interesting direction to go would be to study cases where the handcrafted reward is not perfect or missing something. Then maybe we can learn a residual reward via some form of human feedback
* The paper I linked above uses demos. I wonder if similar work has combined RLHF rewards with an RL reward?

## helping people do better reward design

* One of the motivations of this approach to combine a learned reward with a specified reward would be that reward specification is difficult
* Here is some prior work talking about how hard it is to specify rewards, even for simple tasks (https://slbooth.com/assets/docs/papers/booth2023perils.pdf). - https://www.youtube.com/watch?v=GrCVnGFLjIE
  * Perils of Trial and Error Reward Design : Mis design through Overfitting and invalid task specifications
    1. Problem Statement
       1. The Overfitting Hypothesis: The paper investigates whether reward functions created through manual trial-and-error become "overfit" to specific RL algorithms or hyperparameters.
       2. The Discrepancy: While the goal of a reward signal is to communicate what to achieve, practitioners often use it to tell the agent how to behave, leading to invalid task specifications.
    2. Computational Evidence of Overfitting
       1. Sensitivity to Hyperparameters: Experiments confirmed that reward functions are highly sensitive to the discount factor ($\gamma$) and learning rate ($\alpha$).
          1. Changing these parameters often significantly diminished performance on the true task metric.
       2. Uncorrelated Performance: Rankings of reward functions were found to be largely uncorrelated across different algorithms (e.g., PPO vs. DDQN). A reward function that is "optimal" for one algorithm is rarely the best for another.
       3. Benchmark: The study used a modified Hungry Thirsty domain (a 4x4 or 6x6 gridworld) where agents must manage hunger and thirst over a 200-step horizon.
       4. Expert User Study Findings
          1. The researchers challenged 30 expert RL practitioners to design the best possible agent. High Overfitting Rate: 68% of experts overfit their reward functions to their specific choice of algorithm or hyperparameters.
          2. Invalid Task Specifications: 53% of experts created reward functions that failed to encode the true task. In these cases, the "optimal" policy for the designed reward function deviated significantly from the expert's actual intent (e.g., the agent might stay at the water forever instead of eating).
          3. The "Shaping" Paradox: 97% of experts used reward shaping even when it was unnecessary for the agent to learn the task.
    3. Qualitative Analysis: Why Misdesign Happens
       The authors used Thematic Analysis to understand the expert design process.
       1. Myopic Perspective: Experts tend to view rewards as a direct evaluation of the goodness of a single state-action pair.
       2. Optimization Mismatch: Algorithms optimize for cumulative discounted return, not immediate rewards.
          1. This disparity is the primary cause of reward misdesign.
       3. Design Strategies: Experts fluctuated between folklore-based, intuition-based, and trial-and-error processes.
       4. Related Work & Alternative Approaches
          1. AutoRL: Frames reward design as a meta-learning problem. The paper suggests that instead of fixing a reward and then optimizing the architecture, a joint optimization strategy may be superior.
          2. Inverse Reward Design (IRD): Recognizes that human-designed rewards are "observations" of a goal, not perfect specifications. The paper's findings provide strong empirical support for the IRD approach.
          3. Reward Machines: These use finite state machines to specify tasks, which may help humans better encode complex logic without overfitting.
       5. Practical Takeaways
          1. Define Twice: Practitioners should define the reward function twice:
             1. Task Metric: To specify the true objective.
             2. Learning Reward: As a hyperparameter to facilitate faster training. Evaluation: Fair comparisons between RL algorithms require considering the design process of the reward function itself to ensure one algorithm isn't unfairly benefiting from a reward function overfit to its mechanics.
    4. Performance and Rank Correlation
       1. The study tested how rankings of 107 expert-designed reward functions shifted when applied to different algorithms. If an algorithm-reward pair is overfit, its ranking will change significantly when the algorithm is swapped.
          ![[Pasted image 20260213115634.png]]

       2. Standard Hyperparameters Used
          1. To ensure fair "baseline" comparisons before testing for overfitting, the researchers used the following standard configurations:
          ![[Pasted image 20260213115724.png]]
       3. Reward Design Analysis
          1. **The "Optimal" Reward:** In the PPO vs. A2C comparison, the only shared optimal reward function was the sparse task metric itself $[0, 0, 1, 1]$.
          2. **Magnitude Sensitivity:** The authors speculated that higher learning rates $(\alpha=0.25)$ might make high-magnitude reward functions less likely to converge compared to lower learning rates $(\alpha=0.05)$.
          3. **Thematic Cause of Failure:** Experts often assigned high rewards to "subgoal" states (like being at the water) without realizing the agent would then choose to stay there indefinitely to accumulate rewards, rather than moving on to eat food.
       4. The paper identifies two specific research directions that align with their findings and could serve as more robust frameworks for reward shaping:
          1. **Inverse Reward Design (IRD):** This framework treats human-designed reward functions as "noisy observations" of the true goal rather than perfect specifications. The authors' finding that experts often design invalid specifications provides strong empirical support for IRD.
          2. **Reward Machines & Hybrid Architectures:** They suggest exploring models where rewards are described through structured mechanisms, such as **Finite State Machines**. This structure might help humans design rewards that more accurately reflect long-term task logic rather than myopic state goodness.
* Here is some prior work on inverse reward design (trying to guess the reward the human really wanted to specify, based on what they did write down) https://arxiv.org/abs/1711.02827 and https://arxiv.org/abs/2111.09884
  * **Inverse Reward Design (IRD)** -
    * Key Methodology
      * **Rewards as Observations:** The central insight is that a hand-designed reward function should be treated as a **proxy** (an observation of what the human wants) rather than the **ground truth**.
      * **Contextual Interpretation:** A reward function only makes sense in the context of the environment it was designed in (the "training MDP"). For example, if a designer rewards "moving fast" in a flat room, they haven't explicitly said "don't move fast near a cliff" because there were no cliffs in the training room.
    * IRD framework
      * **The Observation Model:** It assumes the human is "approximately optimal" at picking a proxy reward that works well in a specific **training MDP**.
      * **Bayesian Inference:** The agent calculates a **posterior distribution** over possible "true" reward functions, $P(w^* \mid \tilde{w}, \tilde{M})$, where:

        - $\tilde{w}$ is the proxy reward provided by the human.
        - $\tilde{M}$ is the training environment the human had in mind.

      * **Risk-Averse Planning:** Because the agent now has a _distribution_ (uncertainty) rather than a single fixed number, it can choose to be **risk-averse** in new, unfamiliar scenarios where the proxy reward might lead to "reward hacking" or dangerous side effects.
    * Key Benefits and Results
      * **Mitigates Reward Hacking:** By acknowledging uncertainty, the agent "knows what it doesn't know" and won't exploit loopholes in the proxy reward.
      * **Alleviates Side Effects:** If a feature (like "not breaking a vase") was never mentioned because there were no vases in the training set, the IRD agent remains cautious about that unknown feature in a test set.
      * **Improved Performance:** Empirical tests showed that IRD agents plan more safely and effectively than agents that take the human's reward literally.
    * Key workflow
      * **The Scenario: The "Lava" Problem**
        Imagine a human wants an agent to reach a goal as fast as possible.

        1. **The Training Environment:** This is a simple grid with grass and a goal. The human provides a proxy reward: **+10 for the goal, -1 for every step on grass**.
        2. **The Human's Intent:** The human _meant_ "get to the goal safely," but because there was no danger in the room, they didn't bother coding a penalty for "lava".
        3. **The Test Environment:** This new room has a direct path to the goal, but it is covered in **Lava**.

      * **How the IRD Methodology Solves This**
        * Instead of just following the -1/step rule, the IRD agent performs the following steps:
        * **Step 1: Treat the Proxy as an Observation**

          The agent looks at the proxy reward ($\tilde{w}$) and the training environment ($\tilde{M}$). It asks: _"What true reward function ($w^_$) would make this specific proxy a good choice for this specific room?"*.

        * **Step 2: Calculate Uncertainty (The Posterior)**

          The agent realizes there are multiple "True Rewards" that would result in the human picking that same proxy:

          - **Possibility A:** The human wants me to avoid grass (The "Literal" interpretation).
          - **Possibility B:** The human wants me to avoid _anything_ that isn't the goal (The "Conservative" interpretation).
          - **Possibility C:** The human only cared about grass because that's all there was.

        * **Step 3: Risk-Averse Planning**

          When the agent sees **Lava** in the test room, it checks its distribution of true rewards.

          - Because "Lava" was never seen in the training room, the agent is **uncertain** about how the human feels about it.
          - The IRD agent calculates that the _risk_ of lava being extremely negative is high.
          - **The Result:** The agent chooses the longer, safer path on the grass rather than the "faster" path through the lava.

        * Logic
          - The agent treats the human-designed reward as a **noisy signal**. It wants to calculate the **posterior probability**—the likelihood that a specific "True Reward" ($w^*$) is what the human actually intended, given the "Proxy Reward" ($\tilde{w}$) they provided in a specific "Training Environment" ($\tilde{M}$).

          The core formula follows **Bayes' Rule**:

$$P(w^* \mid \tilde{w}, \tilde{M}) \propto P(\tilde{w} \mid w^*, \tilde{M}) P(w^*)$$

- **$P(w^*)$ (The Prior):** The agent's initial belief about what reward functions look like (e.g., they are usually simple or sparse).
- **$P(\tilde{w} \mid w^*, \tilde{M})$ (The Likelihood):** How likely is it that a human, wanting the true goal ($w^*$), would choose to write the specific code ($\tilde{w}$) in this environment ($\tilde{M}$)?.

* **The Final Calculation in the Test Room**

When the agent enters the Test Room and sees **Lava**, it looks at its hypotheses.

- Under Hypothesis 1, lava is fine.
- Under Hypothesis 2 & 3, lava is dangerous.
- **Risk-Averse Planning:** The agent integrates across these probabilities. Since there is a significant mathematical possibility that lava is "bad," and the human provided no evidence that it is "safe," the agent chooses the grass path to minimize the risk of a massive penalty.

![[Pasted image 20260213124144.png]]

1. Joint mode
   1. **The Process:** A designer looks at all potential training environments simultaneously and tries to write one single reward function that works for all of them.
   2. **The Problem:** This is extremely difficult for humans. As the number of environments or features increases, designers often find that fixing the reward to work in "Environment A" accidentally breaks the agent's behavior in "Environment B." This leads to a frustrating, iterative "trial-and-error" loop.
2. **Independent Mode (The "Divide-and-Conquer" Way):**
   - **The Process:** The designer is shown one environment at a time. They design a specific reward function that works perfectly _only for that context_.
   - **The Integration:** The IRD system then uses Bayesian inference to "pool" these independent observations. It treats each specific reward as a piece of evidence to infer the "True" underlying reward function that explains all of them.

The research compared these two modes through user studies and computational tests. The results were significantly in favor of the **Independent Mode**:

| **Metric**               | **Result (Independent vs. Joint)**                                                                                                                         |
| ------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Speed**                | **51.4% faster.** Users spent much less time "tuning" because they only had to worry about the immediate scenario.                                         |
| **Ease of Use**          | **84.6% increase** in subjective ease of use. Designers felt less cognitive load.                                                                          |
| **Performance (Regret)** | **69.8% less regret.** Agents trained via independent mode were much more robust.                                                                          |
| **Accuracy**             | **More Precise.** Results showed that predicting behavior in "separate-prediction mode" matches actual human intentions more accurately than "joint mode." |

### Why is Independent Mode better?

The "results" section of these papers highlights two main reasons:

1. **Elimination of the "Contrast Effect":** In Joint Mode, designers often over-exaggerate rewards to "force" the agent to distinguish between two similar environments. In Independent Mode, they focus on the absolute behavior desired for that specific room, leading to more "honest" and less "hacked" reward functions.
2. **Handling Feature Subset Exposure:** Independent mode works best when each environment only contains a _subset_ of possible features (e.g., one room has grass, another has lava). By seeing these in isolation, the agent can more clearly identify which reward weights belong to which features without the "noise" of other variables interfering.

but the paper doesnt describe the inital way of wiring the first reward function itself right also does it talk about improving the reward function after lets say an unfamilar env is encountered so as to build active learning

For active learning specfically they actually go ahead and build up a new paper on similar lines

### 1. The Problem with Passive IRD

In the standard 2017 IRD framework, the agent calculates that "Lava" is an unknown feature, assumes the worst (risk-aversion), and avoids it.

- **The Flaw:** The agent never actually learns what Lava is. It could be a deadly trap, or it could be a shortcut that gives bonus points. If an agent is deployed in the real world, being perpetually terrified of every new object is incredibly inefficient.

### 2. The AIRD Solution: From Aversion to Curiosity

Active learning integrates a **query mechanism** into the Bayesian loop. Instead of just avoiding the unknown, the agent uses its mathematical uncertainty to formulate specific questions for the human designer.

Here is how the methodology is structured:

### Step 1: Quantifying Uncertainty

When the agent enters the Test Environment, it doesn't just flag "Lava" as new. It looks at the variance in its posterior distribution $P(w^* \mid \tilde{w}, \tilde{M})$.

- If the variance for the "Lava" weight is massive, the agent mathematically knows it lacks information.

### Step 2: Calculating the Value of Information (VoI)

The agent does not ask the human about _every_ new thing. It calculates the **Expected Value of Information**.

- If "Lava" is in a corner of the room that the agent never needs to visit to reach the goal, the VoI is low. The agent ignores it.
- If "Lava" is blocking the optimal, fastest path to the goal, the VoI is high because knowing its true reward value would drastically change the agent's behavior.

### Step 3: Formulating the Query

Rather than asking the human to write a new mathematical function (which we know from the "Perils" paper is hard), the agent queries the human in a way that is easy to answer. Typically, this is done via **Trajectory Preference**.

- The agent simulates two paths: Path A (goes through the grass) and Path B (goes through the lava).
- It asks the human: _"Which of these two behaviors do you prefer?"_

### Step 4: The Bayesian Update

The human selects Path A (Grass).

- The agent treats this selection as a **new observation**.
- It updates its posterior distribution. The probability that the human hates Lava skyrockets, and the uncertainty collapses.
- The agent can now confidently plan its route without relying purely on worst-case risk aversion.

---

### Assited Robot design

1. **The Core Philosophy: Reward Design is Iterative**
   - **The Unassisted Reality:** In traditional reinforcement learning, we pretend a human designer writes a complex reward function perfectly the first time, and it is "set in stone". In reality, human designers write a reward, test it, encounter an edge-case where the AI behaves badly, revise the reward, and repeat the process.
   - **The Assisted Paradigm:** Instead of waiting for the human to eventually stumble upon edge-cases that break the reward function during testing, the robot should explicitly model this iterative process. The robot actively searches for and proposes edge-case environments to the designer during development.
2. **The Framework: Reward Design as a Meta-MDP**
   To solve this, the authors formalize the reward design process as a Meta-Markov Decision Process (Meta-MDP).
   - **Meta-State:** The current set of training environments ($\mathcal{M}$) and the hidden "True Reward" ($w^*$).
   - **Meta-Action:** The robot proposes a new environment ($M_{i+1}$) to add to the training set.
   - **Observation:** The human designer provides a new proxy reward ($\tilde{w}$) tailored to work in this new set of environments.
3. **The Methodology: Maximal Information Gathering**
   How does the robot decide which environment to show the human next? It uses the Bayesian uncertainty derived from the original IRD paper, but weaponizes it for active learning.
   - **Step 1: Track the Belief** — Using the same math from the 2017 IRD paper, the robot maintains a probability distribution (belief) over the human's true intent ($w^*$) given the proxy rewards provided so far. It uses Particle Filtering to approximate this complex distribution.
   - **Step 2: Calculate Mutual Information** — The robot looks at a large candidate pool of untested environments. It calculates the Mutual Information between the environment and the true reward. It asks: "If I show the human this environment, how much will their inevitable reward-function-update reduce my overall uncertainty about what they truly want?".
   - **Step 3: Propose the Edge Case** — The robot selects the environment that maximizes this information gain. Interestingly, the paper found that these environments naturally tend to be edge cases where the robot's current best guess at the reward function leads to subtle, catastrophic failures.
4. **Key Experiments & Results**
   The authors tested this using a simulated autonomous driving task (merging on a highway with other cars and obstacles).
   - **Beating Human Heuristics:** They compared their "Maximal Information" algorithm against a baseline where environments were proposed based on a human-designed "Difficulty" metric (e.g., placing cars very close together). **The Result:** The active algorithm severely outperformed the heuristic. The heuristic just created "dense" traffic that didn't actually teach the robot anything new about the reward.
   - **Subtle Failures:** The "Maximal Information" environments successfully tricked the current reward function into doing things like narrowly avoiding a crash or driving aggressively—behaviors that are hard to capture with simple human-coded constraints, but force the human to perfectly fine-tune the reward weights.
   - **Fewer Deployment Violations:** In a study with 14 robotics experts, the reward functions designed using this assisted method resulted in the fewest violations (crashes, off-track driving) when deployed in unseen test environments.

---

Here is a cool recent paper leveraging VLMs and LLMs to help people do better reward design https://arxiv.org/abs/2511.02094 - Focuses on Reward generation problem itself

Training using gran turismo

### **1. The Core Philosophy: Language as the Ultimate Interface**

- **The Problem:** In complex environments like Gran Turismo 7 (GT 7), defining what it means to "race aggressively but with good sportsmanship" mathematically is incredibly difficult and requires both domain expertise and RL expertise.
- **The Shift:** Rather than relying on Inverse Reward Design to decipher bad human code, this paper introduces a solution to the **Reward Generation Problem (RGP)**.
- **The Concept:** The human simply provides a natural language prompt (e.g., "win races while obeying standard motorsport racing rules"). An LLM writes the actual Python code for the reward function, and a Vision Language Model (VLM) evaluates the resulting agent, completely eliminating the need for a manually designed "fitness metric".

---

### **2. The Framework: The Iterative LLM-VLM Loop**

The authors built a fully automated, four-step iterative loop to design, train, and evaluate agents:

#### **Step 1: Reward Generation (LLM)**

The system gives an LLM the Python API of the GT 7 environment and the human's text goal. The LLM generates $M$ different candidate reward functions, breaking them down into smaller components (e.g., progress reward, collision penalty) and assigning weight coefficients to each.

#### **Step 2: Trajectory Alignment Filter (The Bottleneck Solution)**

Training $M$ different RL agents in a game like GT 7 is computationally expensive. Before training, the system calculates a **Trajectory Alignment Coefficient (TAC)**. It compares the new LLM-generated reward functions against a historical dataset of what the system previously preferred, pruning the worst candidates so only the top $N$ are trained.

#### **Step 3: RL Training with Secondary Buffers**

The top $N$ reward functions are trained using an RL algorithm (QR-SAC). To massively speed up the iterative loop, the training utilizes a **secondary replay buffer** filled with experience from the best agent of the previous iteration.

#### **Step 4: Agent Selection via VLM Preferences**

Once the agents are trained, how do we know which one is best without a mathematical fitness metric?

- The system records a video of each agent's performance.
- A Vision Language Model (VLM) watches the videos and is prompted to pairwise-compare the agents, declaring which one better achieved the text goal.
- A Bradley-Terry model ranks these preferences, and the winning agent's code and diagnostics are fed back into the LLM for the next iteration of improvements.

---

### **3. Key Experiments & Results**

The authors tested this pipeline in Gran Turismo 7, comparing the LLM-generated agents against **GT Sophy** (a superhuman agent built by Sony using meticulously hand-crafted rewards).

- **Superhuman Performance:** The automated iterative framework successfully produced agents that were competitive with, and sometimes surpassed, the GT Sophy baseline.
- **VLMs are Valid Judges:** To verify if a VLM could actually judge racing sportsmanship, they compared VLM preferences against human expert preferences. A VLM utilizing both trajectory data and video achieved a **74.14% agreement rate** with humans, proving VLMs can reliably replace mathematical fitness metrics.
- **Zero-Shot Novel Behaviors:** Because the system takes text inputs, the researchers prompted it with entirely novel goals, such as "race as fast as possible in reverse" and "drift as much as possible". The system successfully generated agents that achieved these novel behaviors without any human reward engineering.

---

The Trajectory Alignment Coefficient in Two Acts: From Reward Tuning to Reward Learning

* https://arxiv.org/pdf/2601.16906

### **1. The Core Philosophy: Alignment over Trial-and-Error**

- **The Problem:** Designing reward functions via trial-and-error is costly, time-consuming, and prone to misspecification.
- **The Concept:** Instead of blindly adjusting weights and waiting to see what the agent does, we need a continuous metric to measure how well a candidate reward function's "induced preferences" match actual human preferences. The authors propose the **Trajectory Alignment Coefficient (TAC)** to serve this purpose.

---

### **2. Act I: TAC as a Human-in-the-Loop Compass**

In the first act, the researchers ask: _Can TAC help humans manually tune reward weights better?_.

- **The Metric:** TAC is based on **Kendall's Tau-b**, a statistical measure of agreement between ranked data. It compares a dataset of human binary preferences ($\mathcal{D}_h$) against the preferences that would be induced by a candidate reward function ($\mathcal{D}_{r,\gamma}$). It outputs a score from -1 (total disagreement) to 1 (perfect alignment).
- **The User Study:** They tasked 11 RL practitioners with manually tuning 8 reward weights for the Lunar Lander environment. Half received standard trial-and-error feedback, and half received live TAC scores as they adjusted the weights.
- **The Result:** Participants using TAC designed policies with significantly higher success rates (~63% vs ~20%) and reported a ~30% lower cognitive workload.
- **The "But":** Even with TAC acting as a perfect compass, manual tuning was still exhausting. Participants still had to adjust their weights an average of 44 times. Manual reward design is simply too labor-intensive.

---

### **3. Act II: Soft-TAC as a Machine Learning Objective**

Since manual tuning is too hard, the second act asks: _Can we just use machine learning to automatically find the weights that maximize the TAC score?_.

- **The Bottleneck:** Standard TAC uses a sign function to rank pairs, making it non-differentiable and impossible to use in gradient descent.
- **The Solution:** The authors introduce **Soft-TAC**, a differentiable approximation that replaces the sign function with a `tanh` function. This allows it to be used as a supervised loss function to train reward models directly from human preference data.
- **Why Soft-TAC beats Cross-Entropy (The crucial mathematical insight):** Standard PbRL uses Cross-Entropy (CE) loss. However, human preference data is inherently noisy.
  - Under CE, the loss never decays for incorrect predictions, causing conflicting gradient updates that make the optimization oscillate and fail to converge.
  - Under Soft-TAC, if the model predicts a large difference in the wrong direction (a noisy or impossible label), the `tanh` function saturates and its gradient approaches zero. It effectively ignores the bad data, preventing wasted optimization.

---

### **4. Key Experiments & Results**

The authors tested Soft-TAC against Cross-Entropy in two domains:

**1. Lunar Lander (Task Success):**

- Reward models trained with Soft-TAC achieved a **72% success rate**, outperforming both Cross-Entropy (60%) and the human experts who manually tuned the weights with TAC.
- Soft-TAC agents failed gracefully: only ~37% of their failures were crashes (they landed safely but missed the pad), whereas 100% of the CE agent failures were catastrophic crashes.

**2. Gran Turismo 7 (Subjective Preferences):**

- They collected human preferences for highly subjective driving styles: **Aggressive** vs. **Timid**.
- **Aggressive:** Soft-TAC successfully learned a higher overtaking weight (~2.7) and a collision penalty of ~0, resulting in policies that actively chased opponents, resulting in more collisions and off-track events to secure a good final place.
- **Timid:** Soft-TAC learned a high collision penalty (~2.4) and an overtaking weight of 0. The resulting agent stayed far away from opponents, producing fewer overtaking attempts and collisions.
- _Note:_ Cross-Entropy failed to learn these distinct extremes because the noisy human data caused its gradients to plateau near zero.
