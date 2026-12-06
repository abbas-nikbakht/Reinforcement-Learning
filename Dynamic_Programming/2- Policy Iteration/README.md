# GridWorld 3×4 — Policy Iteration

<p align="center"> <img src="./assets/demo.gif" width="800"> </p>

This project demonstrates how the **Policy Iteration** algorithm can be used to find an optimal policy in a stochastic 3×4 GridWorld environment.

The application is built using Python, Gymnasium, Plotly, and Dash. It provides an interactive visualization of the GridWorld and illustrates how policy evaluation and policy improvement work together to find an optimal policy.

* * *

## 😊 **Overview**

**Policy Iteration** is a Dynamic Programming algorithm used in Reinforcement Learning to find an optimal policy for a Markov Decision Process (MDP).

In this project, a 3×4 GridWorld environment is created with a starting state, a goal, a hole, and a wall. The environment uses stochastic transitions, meaning that an action does not always lead to the intended next state.

Policy Iteration consists of two main steps:

### 1\. Policy Evaluation

In this step, the state-value function is estimated for the current policy using the Bellman Expectation Equation:

```math
V^\pi(s)=\sum_a \pi(a|s)\sum_{s',r}p(s',r|s,a)[r+\gamma V^\pi(s')]
```

The state values are repeatedly updated until the maximum change between successive estimates becomes smaller than a predefined threshold.

```math
\Delta=\max_s|V_{\text{new}}(s)-V_{\text{old}}(s)|
```

The stopping condition is:

```math
\Delta < \theta
```

### 2\. Policy Improvement

After evaluating the current policy, the policy is improved by selecting the action that maximizes the expected return for each state.

The policy improvement step is based on the Bellman Optimality Equation:

```math
\pi_{\text{new}}(s)=\arg\max_a\sum_{s',r}p(s',r|s,a)[r+\gamma V^\pi(s')]
```

This process updates the policy by choosing the best action according to the current state-value estimates.

### Policy Iteration Process

Policy Evaluation and Policy Improvement are repeated until the policy no longer changes.

```
Initialize Policy
       |
       v
Policy Evaluation
       |
       v
Policy Improvement
       |
       v
Policy Stable?
    /      \
  No        Yes
  |          |
  v          v
Repeat    Optimal Policy
```

When the policy becomes stable, the algorithm has found an optimal policy.

* * *

## Technologies

| **Technology** | **Purpose** |
| --- | --- |
| Python | Core programming language |
| Gymnasium | GridWorld environment and transition dynamics |
| NumPy | Numerical computations |
| Plotly | Interactive GridWorld visualization |
| Dash | Interactive web application |
| 🎯 Dynamic Programming | Policy evaluation and policy improvement |

* * *

## Installation

Install the required dependencies:

```
pip install dash plotly gymnasium numpy
```

* * *

## 📂 Project Files

- `**Policy_Iteration.py**` — Implements the Policy Iteration algorithm, combining iterative policy evaluation and policy improvement using a custom 3×4 GridWorld environment.
  
- `**GridWorld_DP_Explanation.ipynb**` — Provides a step-by-step Jupyter Notebook implementation, including explanations of the GridWorld environment, transition model, policy, value function, policy evaluation, and policy improvement.
  

* * *

## Run the Application

Run the Python script:

```
python Policy_Iteration.py
```

Replace `Policy_Iteration.py` with the actual name of your Python file if necessary.

After starting the application, open the following local URL in your browser:

[http://127.0.0.1:8051](http://127.0.0.1:8051)

* * *

## Future Improvements

Possible extensions of this project include:

- ✅ Implement policy evaluation for the current policy.
  
- ✅ Implement policy improvement using the state-value function.
  
- ✅ Repeat evaluation and improvement until the policy becomes stable.
  
- Display state-value estimates directly inside the GridWorld.
  
- Add an option to modify the initial policy.
  
- Allow users to adjust the discount factor γ.
  
- Add a reset button to restart the algorithm.
  
- Improve the visualization and user interface.
  

* * *

## Author

**Abbas Nikbakht**

This project was developed to demonstrate **Policy Iteration** and understand how Dynamic Programming can be used to find an optimal policy in Reinforcement Learning.
