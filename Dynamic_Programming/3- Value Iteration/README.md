# GridWorld 3×4 — Value Iteration

<p align="center"> <img src="./assets/demo.gif" width="800"> </p>

This project demonstrates how the **Value Iteration** algorithm can be used to find an optimal policy in a stochastic 3×4 GridWorld environment.

The application is built using Python, Gymnasium, Plotly, and Dash. It provides an interactive visualization of the GridWorld and illustrates how iterative state-value updates can be used to find an optimal policy.

* * *

## 😊 **Overview**

**Value Iteration** is a Dynamic Programming algorithm used in Reinforcement Learning to find an optimal policy for a Markov Decision Process (MDP).

In this project, a 3×4 GridWorld environment is created with a starting state, a goal, a hole, and a wall. The environment uses stochastic transitions, meaning that an action does not always lead to the intended next state.

Value Iteration combines policy evaluation and policy improvement into a single iterative update process.

The algorithm consists of the following main steps:

### 1\. Value Initialization

The state-value function is initially assigned a value for each state.

```math   
V\_0(s)=0  
```

Terminal states, such as the goal and the hole, are handled according to the environment's terminal-state conditions.

### 2\. Value Update

At each iteration, the state-value function is updated using the Bellman Optimality Equation:
$$
V(s) \leftarrow
\max_a \sum_{s',r} p(s',r \mid s,a)
\left[r + \gamma V(s')\right]
$$


For each state, the algorithm calculates the expected return of every possible action and selects the maximum value.

The value function is repeatedly updated until the maximum change between successive iterations becomes smaller than a predefined threshold.

```math  
Delta=\\max\_s|V\_{k+1}(s)-V\_k(s)|  
```

The stopping condition is:

$$
\Delta \leq \theta
$$

### 3\. Policy Extraction

After the value function converges, an optimal policy is extracted by selecting the action that maximizes the expected return in each state.
$$
q(s,a) = \sum_{s',r} p(s',r \mid s,a)
\left[r + \gamma V(s')\right]
$$

Then choose the action with the highest expected return:

$$
\pi^*(s) = \arg\max_a q(s,a)
$$

This step determines the best action for each state using the converged state-value function.

### Value Iteration Process

Value Iteration repeatedly updates the state-value function until convergence. Once the value function converges, the optimal policy is extracted.

\`\`\`  
Initialize Value Function  
|  
v  
Value Update  
|  
v  
Calculate Δ  
|  
v  
Converged?  
/ \\  
No Yes  
| |  
v v  
Repeat Extract Optimal Policy  
|  
v  
Optimal Policy  
\`\`\`

When the value function converges, the algorithm can extract an optimal policy for the environment.

* * *

## Technologies

| **Technology** | **Purpose** |
| --- | --- |
| Python | Core programming language |
| Gymnasium | GridWorld environment and transition dynamics |
| NumPy | Numerical computations |
| Plotly | Interactive GridWorld visualization |
| Dash | Interactive web application |
| 🎯 Dynamic Programming | Value iteration and optimal policy extraction |

* * *

## Installation

Install the required dependencies:

\`\`\`bash  
pip install dash plotly gymnasium numpy  
\`\`\`

* * *

## 📂 Project Files

- **Value\_Iteration.py** — Implements the Value Iteration algorithm, repeatedly updating the state-value function using the Bellman Optimality Equation and extracting an optimal policy in a custom 3×4 GridWorld environment.
  
- **GridWorld\_DP\_Explanation.ipynb** — Provides a step-by-step Jupyter Notebook implementation, including explanations of the GridWorld environment, transition model, value function, Bellman Optimality Equation, value iteration, and optimal policy extraction.
  

* * *

## Run the Application

Run the Python script:

\`\`\`bash  
python Value\_Iteration.py  
\`\`\`

Replace `Value_Iteration.py` with the actual name of your Python file if necessary.

After starting the application, open the following local URL in your browser:

[http://127.0.0.1:8051](http://127.0.0.1:8051)

* * *

## Future Improvements

Possible extensions of this project include:

- ✅ Implement iterative state-value updates using the Bellman Optimality Equation.
  
- ✅ Calculate the maximum change (Δ) between successive value estimates.
  
- ✅ Repeat value updates until the convergence condition is satisfied.
  
- ✅ Extract the optimal policy from the converged value function.
  
- Add an option to modify the initial value function.
  
- Allow users to adjust the discount factor γ.
  
- ✅ Add a reset button to restart the algorithm.
  

* * *

## Author

**Abbas Nikbakht**

This project was developed to demonstrate **Value Iteration** and understand how Dynamic Programming can be used to find an optimal policy in Reinforcement Learning.
