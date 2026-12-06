from dash import Dash, dcc, html, Input, Output, State, callback
import plotly.graph_objects as go
from dash import ctx,no_update
import gymnasium as gym
import numpy as np
import random as random


######################  Description #######################

#        Grilled Word 3x4 Dynamic Programing example

############################################################


# Environment creation.
class GridWorld3x4():
    
    def __init__(self):
        ##
        self.env = gym.make(
            "FrozenLake-v1",
            desc=["SFFG",
                  "FFFH",
                  "FFFF"],
            is_slippery=True,
        )
        
        
        # state 0 
        self.env.unwrapped.P[0][0] = [
            (0.8, 0, -0.04, False), # (prob, next_state, reward, terminated)
            (0.1, 0, -0.04, False),
            (0.1, 4, -0.04, False)
        ]
        
        self.env.unwrapped.P[0][1] = [
            (0.8, 4, -0.04, False), # (prob, next_state, reward, terminated)
            (0.1, 0, -0.04, False),
            (0.1, 1, -0.04, False)
        ]
        
        self.env.unwrapped.P[0][2] = [
            (0.8, 1, -0.04, False), # (prob, next_state, reward, terminated)
            (0.1, 0, -0.04, False),
            (0.1, 4, -0.04, False)
        ]
        
        self.env.unwrapped.P[0][3] = [
            (0.8, 0, -0.04, False), # (prob, next_state, reward, terminated)
            (0.1, 0, -0.04, False),
            (0.1, 1, -0.04, False)
        ]
        
        # state 1 
        self.env.unwrapped.P[1][0] = [
            (0.8, 0, -0.04, False), # (prob, next_state, reward, terminated)
            (0.1, 1, -0.04, False),
            (0.1, 1, -0.04, False)
        ]
        self.env.unwrapped.P[1][1] = [
            (0.8, 1, -0.04, False), # (prob, next_state, reward, terminated)
            (0.1, 0, -0.04, False),
            (0.1, 2, -0.04, False)
        ]
        self.env.unwrapped.P[1][2] = [
            (0.8, 2, -0.04, False), # (prob, next_state, reward, terminated)
            (0.1, 1, -0.04, False),
            (0.1, 1, -0.04, False)
        ]
        self.env.unwrapped.P[1][3] = [
            (0.8, 1, -0.04, False), # (prob, next_state, reward, terminated)
            (0.1, 0, -0.04, False),
            (0.1, 2, -0.04, False)
        ]
        
        # state 2 
        self.env.unwrapped.P[2][0] = [
            (0.8, 1, -0.04, False), # (prob, next_state, reward, terminated)
            (0.1, 2, -0.04, False),
            (0.1, 6, -0.04, False)
        ]
        self.env.unwrapped.P[2][1] = [
            (0.8, 6, -0.04, False), # (prob, next_state, reward, terminated)
            (0.1, 1, -0.04, False),
            (0.1, 3, 1-0.04, True)
        ]
        self.env.unwrapped.P[2][2] = [
            (0.8, 3, 1-0.04, True), # (prob, next_state, reward, terminated)
            (0.1, 2, -0.04, False),
            (0.1, 6, -0.04, False)
        ]
        self.env.unwrapped.P[2][3] = [
            (0.8, 2, -0.04, False), # (prob, next_state, reward, terminated)
            (0.1, 3, 1-0.04, True),
            (0.1, 1, -0.04, False)
        ]
        
        # state 3 
         # Terminal
         
        # state 4 
        self.env.unwrapped.P[4][0] = [
            (0.8, 4, -0.04, False), # (prob, next_state, reward, terminated)
            (0.1, 0, -0.04, False),
            (0.1, 8, -0.04, False)
        ]
        self.env.unwrapped.P[4][1] = [
            (0.8, 8, -0.04, False), # (prob, next_state, reward, terminated)
            (0.1, 4, -0.04, False),
            (0.1, 4, -0.04, False)
        ]
        self.env.unwrapped.P[4][2] = [
            (0.8, 4, -0.04, False), # (prob, next_state, reward, terminated)
            (0.1, 0, -0.04, False),
            (0.1, 8, -0.04, False)
        ]
        self.env.unwrapped.P[4][3] = [
            (0.8, 0, -0.04, False), # (prob, next_state, reward, terminated)
            (0.1, 4, -0.04, False),
            (0.1, 4, -0.04, False)
        ]
        
        # state 5 
            # Wall
            
        # state 6 
        self.env.unwrapped.P[6][0] = [
            (0.8, 6, -0.04, False), # (prob, next_state, reward, terminated)
            (0.1, 2, -0.04, False),
            (0.1, 10, -0.04, False)
        ]
        self.env.unwrapped.P[6][1] = [
            (0.8, 10, -0.04, False), # (prob, next_state, reward, terminated)
            (0.1, 6, -0.04, False),
            (0.1, 7, -1-0.04, True)
        ]
        self.env.unwrapped.P[6][2] = [
            (0.8, 7, -1-0.04, True), # (prob, next_state, reward, terminated)
            (0.1, 2, -0.04, False),
            (0.1, 10, -0.04, False)
        ]
        self.env.unwrapped.P[6][3] = [
            (0.8, 2, -0.04, False), # (prob, next_state, reward, terminated)
            (0.1, 6, -0.04, False),
            (0.1, 7, -1-0.04, True)
        ]
        
        # state 7 
            # Terminal
            
        # state 8 
        self.env.unwrapped.P[8][0] = [
            (0.8, 8, -0.04, False), # (prob, next_state, reward, terminated)
            (0.1, 4, -0.04, False),
            (0.1, 8, -0.04, False)
        ]
        self.env.unwrapped.P[8][1] = [
            (0.8, 8, -0.04, False), # (prob, next_state, reward, terminated)
            (0.1, 8, -0.04, False),
            (0.1, 9, -0.04, False)
        ]
        self.env.unwrapped.P[8][2] = [
            (0.8, 9, -0.04, False), # (prob, next_state, reward, terminated)
            (0.1, 4, -0.04, False),
            (0.1, 8, -0.04, False)
        ]
        self.env.unwrapped.P[8][3] = [
            (0.8, 4, -0.04, False), # (prob, next_state, reward, terminated)
            (0.1, 9, -0.04, False),
            (0.1, 8, -0.04, False)
        ]
        
        # state 9 
        self.env.unwrapped.P[9][0] = [
            (0.8, 8, -0.04, False), # (prob, next_state, reward, terminated)
            (0.1, 9, -0.04, False),
            (0.1, 9, -0.04, False)
        ]
        self.env.unwrapped.P[9][1] = [
            (0.8, 9, -0.04, False), # (prob, next_state, reward, terminated)
            (0.1, 8, -0.04, False),
            (0.1, 10, -0.04, False)
        ]
        self.env.unwrapped.P[9][2] = [
            (0.8, 10, -0.04, False), # (prob, next_state, reward, terminated)
            (0.1, 9, -0.04, False),
            (0.1, 9, -0.04, False)
        ]
        self.env.unwrapped.P[9][3] = [
            (0.8, 9, -0.04, False), # (prob, next_state, reward, terminated)
            (0.1, 8, -0.04, False),
            (0.1, 10, -0.04, False)
        ]
        
        # state 10 
        self.env.unwrapped.P[10][0] = [
            (0.8, 9, -0.04, False), # (prob, next_state, reward, terminated)
            (0.1, 6, -0.04, False),
            (0.1, 10, -0.04, False)
        ]
        self.env.unwrapped.P[10][1] = [
            (0.8, 10, -0.04, False), # (prob, next_state, reward, terminated)
            (0.1, 9, -0.04, False),
            (0.1, 11, -0.04, False)
        ]
        self.env.unwrapped.P[10][2] = [
            (0.8, 11, -0.04, False), # (prob, next_state, reward, terminated)
            (0.1, 6, -0.04, False),
            (0.1, 10, -0.04, False)
        ]
        self.env.unwrapped.P[10][3] = [
            (0.8, 6, -0.04, False), # (prob, next_state, reward, terminated)
            (0.1, 11, -0.04, False),
            (0.1, 9, -0.04, False)
        ]
        
        # state 11 
        self.env.unwrapped.P[11][0] = [
            (0.8, 10, -0.04, False), # (prob, next_state, reward, terminated)
            (0.1, 7, -1-0.04, True),
            (0.1, 11, -0.04, False)
        ]
        self.env.unwrapped.P[11][1] = [
            (0.8, 11, -0.04, False), # (prob, next_state, reward, terminated)
            (0.1, 10, -0.04, False),
            (0.1, 11, -0.04, False)
        ]
        self.env.unwrapped.P[11][2] = [
            (0.8, 11, -0.04, False), # (prob, next_state, reward, terminated)
            (0.1, 7, -1-0.04, True),
            (0.1, 11, -0.04, False)
        ]
        self.env.unwrapped.P[11][3] = [
            (0.8, 7, -1-0.04, True), # (prob, next_state, reward, terminated)
            (0.1, 10, -0.04, False),
            (0.1, 11, -0.04, False)
        ]
        
        
        
    def step(self, state_initial, action): 
        ### state_inital
        self.env.reset()
        
        base = self.env.unwrapped
        base.s = state_initial 
        
        state, reward, terminated, truncated, info = self.env.step(action)

        return state, reward, terminated, truncated, info

    def reset(self,seed):
        self.env.reset(seed=seed)
        


# policy(state)
policy_pi = {
    (0): 2,
    (1): 0,
    (2): 0,
    (4): 3,
    (6): 2,
    (8): 3,
    (9): 1,
    (10): 3,
    (11): 3, 
} 


v = {
    (0): 0,
    (1): 0,
    (2): 0,
    (3): 0,
    (4): 0,
    (5): 0,
    (6): 0,
    (7): 0,
    (8): 0,
    (9): 0,
    (10): 0,
    (11): 0, 
} 

########################## Parameters #####################
theta=0.0001
delta = float("inf")
# enviroment
EnviGridWorld3x4 = GridWorld3x4()

P=EnviGridWorld3x4.env.unwrapped.P    

##########################################################
##########################################################

def argmax(q,s):
    
    # When all Qs are equal, choose one at random from the 
    # maximum actions (which are all of them initially).    
    max_q_hat_s = max(q)
    
    best_actions=[]
    for i, v in enumerate(q):
        if np.isclose(v, max_q_hat_s):
            best_actions.append(i)
    
    
    best_action = random.choice(best_actions)
    
    return best_action


###### Plot grild world 3*4 #####
fig = go.Figure()

fig.add_shape(type="rect",x0=0,y0=0,x1=1,y1=1,line=dict(color="black", width=3))
fig.add_shape(type="rect",x0=0,y0=1,x1=1,y1=2,line=dict(color="black", width=3))
fig.add_shape(type="rect",x0=0,y0=2,x1=1,y1=3,line=dict(color="black", width=3))
#
fig.add_shape(type="rect",x0=1,y0=0,x1=2,y1=1,line=dict(color="black", width=3))
fig.add_shape(type="rect",x0=1,y0=1,x1=2,y1=2,line=dict(color="black", width=3)
              ,fillcolor="black",)
fig.add_shape(type="rect",x0=1,y0=2,x1=2,y1=3,line=dict(color="black", width=3),)
#
fig.add_shape(type="rect",x0=2,y0=0,x1=3,y1=1,line=dict(color="black", width=3))
fig.add_shape(type="rect",x0=2,y0=1,x1=3,y1=2,line=dict(color="black", width=3))
fig.add_shape(type="rect",x0=2,y0=2,x1=3,y1=3,line=dict(color="black", width=3))
#
fig.add_shape(type="rect",x0=3,y0=0,x1=4,y1=1,line=dict(color="black", width=3))
fig.add_shape(type="rect",x0=3,y0=1,x1=4,y1=2,line=dict(color="black", width=3),
              fillcolor="red")
fig.add_shape(type="rect",x0=3,y0=2,x1=4,y1=3,line=dict(color="black", width=3),
              fillcolor="green")

# for text states
k=0
for i in [3,2,1]:
    for ii in [0,1,2,3]:
        fig.add_annotation(x=ii+ 0.15,y=i- 0.1,text=f"s{k}",showarrow=False,font=dict(size=14))
        k=k+1
    
##
fig.update_xaxes(range=[0, 4],showticklabels=False,showgrid=False,
                 zeroline=False,scaleanchor="y",scaleratio=1)
fig.update_yaxes(range=[0, 3],showticklabels=False,showgrid=False,
                 zeroline=False)
fig.update_layout(plot_bgcolor="white",paper_bgcolor="white")

base_annotations = list(fig.layout.annotations)

### To display the Flash Policy in the game
def display_Flash_Policy(state,policy_pi):
    
    
    
    # row 0 

    if state==0:
        if policy_pi[state]==0:
            fig.add_annotation(x=0.48, y=2.55,text="<b> ← </b>",showarrow=False,font=dict(size=50, color="red"))

        if policy_pi[state]==1:
            fig.add_annotation(x=0.48, y=2.55,text="<b> ↓ </b>",showarrow=False,font=dict(size=50, color="red"))

        if policy_pi[state]==2:
            fig.add_annotation(x=0.48, y=2.55,text="<b> → </b>",showarrow=False,font=dict(size=50, color="red"))

        if policy_pi[state]==3:
            fig.add_annotation(x=0.48, y=2.55,text="<b> ↑ </b>",showarrow=False,font=dict(size=50, color="red"))
            
    if state==1:
        if policy_pi[state]==0:
            fig.add_annotation(x=1.48, y=2.55,text="<b> ← </b>",showarrow=False,font=dict(size=50, color="red"))

        if policy_pi[state]==1:
            fig.add_annotation(x=1.48, y=2.55,text="<b> ↓ </b>",showarrow=False,font=dict(size=50, color="red"))

        if policy_pi[state]==2:
            fig.add_annotation(x=1.48, y=2.55,text="<b> → </b>",showarrow=False,font=dict(size=50, color="red"))

        if policy_pi[state]==3:
            fig.add_annotation(x=1.48, y=2.55,text="<b> ↑ </b>",showarrow=False,font=dict(size=50, color="red"))
            
    if state==2:
        if policy_pi[state]==0:
            fig.add_annotation(x=2.48, y=2.55,text="<b> ← </b>",showarrow=False,font=dict(size=50, color="red"))

        if policy_pi[state]==1:
            fig.add_annotation(x=2.48, y=2.55,text="<b> ↓ </b>",showarrow=False,font=dict(size=50, color="red"))

        if policy_pi[state]==2:
            fig.add_annotation(x=2.48, y=2.55,text="<b> → </b>",showarrow=False,font=dict(size=50, color="red"))

        if policy_pi[state]==3:
            fig.add_annotation(x=2.48, y=2.55,text="<b> ↑ </b>",showarrow=False,font=dict(size=50, color="red"))
       
            
    # row 1
    if state==4:
        if policy_pi[state]==0:
            fig.add_annotation(x=0.48, y=1.55,text="<b> ← </b>",showarrow=False,font=dict(size=50, color="red"))

        if policy_pi[state]==1:
            fig.add_annotation(x=0.48, y=1.55,text="<b> ↓ </b>",showarrow=False,font=dict(size=50, color="red"))

        if policy_pi[state]==2:
            fig.add_annotation(x=0.48, y=1.55,text="<b> → </b>",showarrow=False,font=dict(size=50, color="red"))

        if policy_pi[state]==3:
            fig.add_annotation(x=0.48, y=1.55,text="<b> ↑ </b>",showarrow=False,font=dict(size=50, color="red"))
   
    if state==6:
        if policy_pi[state]==0:
            fig.add_annotation(x=2.48, y=1.55,text="<b> ← </b>",showarrow=False,font=dict(size=50, color="red"))

        if policy_pi[state]==1:
            fig.add_annotation(x=2.48, y=1.55,text="<b> ↓ </b>",showarrow=False,font=dict(size=50, color="red"))

        if policy_pi[state]==2:
            fig.add_annotation(x=2.48, y=1.55,text="<b> → </b>",showarrow=False,font=dict(size=50, color="red"))

        if policy_pi[state]==3:
            fig.add_annotation(x=2.48, y=1.55,text="<b> ↑ </b>",showarrow=False,font=dict(size=50, color="red"))
              
        
    # row 2
    if state==8:
        if policy_pi[state]==0:
            fig.add_annotation(x=0.48, y=0.55,text="<b> ← </b>",showarrow=False,font=dict(size=50, color="red"))

        if policy_pi[state]==1:
            fig.add_annotation(x=0.48, y=0.55,text="<b> ↓ </b>",showarrow=False,font=dict(size=50, color="red"))

        if policy_pi[state]==2:
            fig.add_annotation(x=0.48, y=0.55,text="<b> → </b>",showarrow=False,font=dict(size=50, color="red"))

        if policy_pi[state]==3:
            fig.add_annotation(x=0.48, y=0.55,text="<b> ↑ </b>",showarrow=False,font=dict(size=50, color="red"))
     
    if state==9:
        if policy_pi[state]==0:
            fig.add_annotation(x=1.48, y=0.55,text="<b> ← </b>",showarrow=False,font=dict(size=50, color="red"))

        if policy_pi[state]==1:
            fig.add_annotation(x=1.48, y=0.55,text="<b> ↓ </b>",showarrow=False,font=dict(size=50, color="red"))

        if policy_pi[state]==2:
            fig.add_annotation(x=1.48, y=0.55,text="<b> → </b>",showarrow=False,font=dict(size=50, color="red"))

        if policy_pi[state]==3:
            fig.add_annotation(x=1.48, y=0.55,text="<b> ↑ </b>",showarrow=False,font=dict(size=50, color="red"))
   
    if state==10:
        if policy_pi[state]==0:
            fig.add_annotation(x=2.49, y=0.55,text="<b> ← </b>",showarrow=False,font=dict(size=50, color="red"))

        if policy_pi[state]==1:
            fig.add_annotation(x=2.49, y=0.55,text="<b> ↓ </b>",showarrow=False,font=dict(size=50, color="red"))

        if policy_pi[state]==2:
            fig.add_annotation(x=2.49, y=0.55,text="<b> → </b>",showarrow=False,font=dict(size=50, color="red"))

        if policy_pi[state]==3:
            fig.add_annotation(x=2.49, y=0.55,text="<b> ↑ </b>",showarrow=False,font=dict(size=50, color="red"))
  
    if state==11:
        if policy_pi[state]==0:
            fig.add_annotation(x=3.49, y=0.55,text="<b> ← </b>",showarrow=False,font=dict(size=50, color="red"))

        if policy_pi[state]==1:
            fig.add_annotation(x=3.49, y=0.55,text="<b> ↓ </b>",showarrow=False,font=dict(size=50, color="red"))

        if policy_pi[state]==2:
            fig.add_annotation(x=3.49, y=0.55,text="<b> → </b>",showarrow=False,font=dict(size=50, color="red"))

        if policy_pi[state]==3:
            fig.add_annotation(x=3.49, y=0.55,text="<b> ↑ </b>",showarrow=False,font=dict(size=50, color="red"))
                        
# row 0 
display_Flash_Policy(0,policy_pi)
display_Flash_Policy(1,policy_pi)
display_Flash_Policy(2,policy_pi)
# row 1 
display_Flash_Policy(4,policy_pi)
display_Flash_Policy(6,policy_pi)
# row 2
display_Flash_Policy(8,policy_pi)
display_Flash_Policy(9,policy_pi)
display_Flash_Policy(10,policy_pi)
display_Flash_Policy(11,policy_pi)

# # row 0 
# fig.add_annotation(x=0.48, y=2.55,text="<b> → </b>",showarrow=False,font=dict(size=50, color="red"))
# fig.add_annotation(x=1.48, y=2.55,text="<b> → </b>",showarrow=False,font=dict(size=50, color="red"))
# fig.add_annotation(x=2.48, y=2.55,text="<b> → </b>",showarrow=False,font=dict(size=50, color="red"))
# # row 1
# fig.add_annotation(x=0.48, y=1.55,text="<b> ↑ </b>",showarrow=False,font=dict(size=50, color="red"))
# fig.add_annotation(x=2.48, y=1.55,text="<b> → </b>",showarrow=False,font=dict(size=50, color="red"))
# # row 2
# fig.add_annotation(x=0.48, y=0.55,text="<b> ↑ </b>",showarrow=False,font=dict(size=50, color="red"))
# fig.add_annotation(x=1.48, y=0.55,text="<b> → </b>",showarrow=False,font=dict(size=50, color="red"))
# fig.add_annotation(x=2.49, y=0.55,text="<b> ↑ </b>",showarrow=False,font=dict(size=50, color="red"))
# fig.add_annotation(x=3.49, y=0.55,text="<b> ↑ </b>",showarrow=False,font=dict(size=50, color="red"))

### for text value state
# row 0
# fig.add_annotation(x=0.48, y=2.2,text=f"v(s0)={v[(0)]:.5f}",showarrow=False,font=dict(size=14),
#                    name="value_s0")
# fig.add_annotation(x=1.48, y=2.2,text=f"v(s1)={v[(1)]:.5f}",showarrow=False,font=dict(size=14),
#                    name="value_s1")
# fig.add_annotation(x=2.48, y=2.2,text=f"v(s2)={v[(2)]:.5f}",showarrow=False,font=dict(size=14),
#                    name="value_s2")
# fig.add_annotation(x=3.48, y=2.2,text=f"v(s3)={v[(3)]:.5f}",showarrow=False,font=dict(size=14),
#                    name="value_s3")
# # row 1
# fig.add_annotation(x=0.48, y=1.2,text=f"v(s4)={v[(4)]:.5f}",showarrow=False,font=dict(size=14),
#                    name="value_s4")
# fig.add_annotation(x=1.48, y=1.2,text=f"v(s5)={v[(5)]:.5f}",showarrow=False,font=dict(size=14),
#                    name="value_s5")
# fig.add_annotation(x=2.48, y=1.2,text=f"v(s6)={v[(6)]:.5f}",showarrow=False,font=dict(size=14),
#                    name="value_s6")
# fig.add_annotation(x=3.48, y=1.2,text=f"v(s7)={v[(7)]:.5f}",showarrow=False,font=dict(size=14),
#                    name="value_s7")
# # row 2
# fig.add_annotation(x=0.48, y=0.2,text=f"v(s8)={v[(8)]:.5f}",showarrow=False,font=dict(size=14),
#                    name="value_s8")
# fig.add_annotation(x=1.48, y=0.2,text=f"v(s9)={v[(9)]:.5f}",showarrow=False,font=dict(size=14),
#                    name="value_s9")
# fig.add_annotation(x=2.49, y=0.2,text=f"v(s10)={v[(10)]:.5f}",showarrow=False,font=dict(size=14),
#                    name="value_s10")
# fig.add_annotation(x=3.49, y=0.2,text=f"v(s11)={v[(11)]:.5f}",showarrow=False,font=dict(size=14),
#                    name="value_s11")


#####################
app = Dash()

app.layout = html.Div([
    



    
    dcc.Graph(
        id='output1_graph',
        figure=fig,  
    style={
        'width': '99vw',
        'height': '94vh',
        'margin': 'auto'
    }
    ),
    
    html.Div(
        dcc.Input(
            id='input1_number',
            type='number',
            placeholder='Enter a number',
            value=0.01

        ),
        style={
            # "display": "flex",
            # "justifyContent": "center",
            "position": "fixed",
            # "bottom": "55px",
            # "width": "100%"
            
            "left": "750px",
            "top": "520px"
        }
    ),
    
    html.Div(
        html.Button("Run Policy Iteration", n_clicks=0, id="input2_button_enter", style={
                "fontSize": "20px",
                "padding": "10px 25px"}),
        style={
            # "display": "flex",
            # "justifyContent": "center",
            "position": "fixed",
            "bottom": "8px",
            "right": "400px",

            # "width": "100%"
        }
        ),
    
    html.Div(
        html.Button("Reset Policy", n_clicks=0, id="Button_Reset_Policy", style={
            "fontSize": "20px",
            "padding": "10px 25px"
        }),
        style={
            "position": "fixed",
            "bottom": "8px",
            "right": "800px",
        }
    ),
    
    # sleep
    dcc.Interval(
        id="input3_sleep",
        interval=1000,      # 1000 ms = 1 second
        n_intervals=0,
        disabled=True
                ),
    
    dcc.Store(
            id="delta_store",
            data=1e10
        ),
    
    dcc.Store(
            id="policy_stable_store",
            data=False
        ),
    
    html.Div(
        "The threshold at which the algorithm stops: θ = ",
            style={
        "position": "fixed",
        "left": "435px",
        "top": "520px"
    }

    ),
            

])

@callback(
    
    Output('output1_graph', 'figure'),
    Output('input3_sleep', 'disabled'),
    Output("delta_store", "data"),
    Output("policy_stable_store", "data"),

    Input('input2_button_enter', 'n_clicks'),
    State("input1_number", "value"),
    Input("input3_sleep", "n_intervals"), # input3
    State("delta_store", "data"), # input4
    State("policy_stable_store", "data"), # input5
    Input('Button_Reset_Policy', 'n_clicks'), # input6 buttun Reset

)


def function(input2_button_enter,input1_number,input3_sleep,delta_store,policy_stable_store,Button_Reset_Policy):

    
    # when button "Run Policy Iteration"  click
    if ctx.triggered_id == "input2_button_enter":
        
        # If the input2_number box does not contain a value
        if input1_number==None:
            disabled=True
            
        else:
            disabled=False
            
        return (no_update,disabled,no_update,no_update)
    
    # when button "Reset Policy"  click
    if ctx.triggered_id== "Button_Reset_Policy":
        
        # Reset Policy
        policy_pi.clear()
        policy_pi.update( {
            (0): 2,
            (1): 0,
            (2): 0,
            (4): 3,
            (6): 2,
            (8): 3,
            (9): 1,
            (10): 3,
            (11): 3, 
        } )
        
        # Reset State Values
        v.clear()

        v.update({
            (0): 0,
            (1): 0,
            (2): 0,
            (3): 0,
            (4): 0,
            (5): 0,
            (6): 0,
            (7): 0,
            (8): 0,
            (9): 0,
            (10): 0,
            (11): 0, 
        })
        
        # Reset Delta
        delta = 1e10  
        
        # Reset Policy Stability
        policy_stable_store = False
    
        # Clear previous arrows
        fig.layout.annotations = list(base_annotations)
    
        # Display initial policy
        for state in [0, 1, 2, 4, 6, 8, 9, 10, 11]:
            display_Flash_Policy(state, policy_pi)
    
        # Stop interval until Run is clicked again
        disabled = True
    
        return (fig,disabled,delta,policy_stable_store)

    # when sleep
    if ctx.triggered_id == "input3_sleep":
        theta=input1_number
        delta = delta_store
        
        # policy_stable= policy_stable_store
        if policy_stable_store==False:
            
            # Policy Evaluation
            if delta >  theta:  # k: Gauss-seidel method
                
                delta=0
                for s in [0,1,2,4,6,8,9,10,11]:
                    
                    v_old= v[s]
            
                    v_new=0
                    a = policy_pi[s]
                    
                    for prob, s_prime, reward, done in P[s][a]:
                        v_new= v_new+ prob*(reward+v[(s_prime)])
                        
                    v[(s)]=v_new
                    
                    # Maximum change in V(s) across all states
                    delta = max(delta, abs(v_old - v_new))
               
                
            # Policy Improvement
            policy_stable_store = True
            for s in [0,1,2,4,6,8,9,10,11]:
            
                
                old_action = policy_pi[s]
                
                q=[]
                for a in [0,1,2,3]:
                    
                    q_s_a=0   
                    for prob, s_prime, reward, done in P[s][a]:
                        q_s_a= q_s_a+ prob*(reward+v[s_prime])
                           
                    q.append(q_s_a)
                
                policy_pi[s]= argmax(q,s)
            
                if old_action != policy_pi[s]:
                    policy_stable_store = False

            fig.layout.annotations = list(base_annotations)
            for state in [0,1,2,4,6,8,9,10,11]:
                display_Flash_Policy(state, policy_pi)

            # # show value state
            # fig.update_annotations(selector=dict(name="value_s0"),text=f"v(s0)={v[(0)]:.5f}")
            # fig.update_annotations(selector=dict(name="value_s1"),text=f"v(s1)={v[(1)]:.5f}")
            # fig.update_annotations(selector=dict(name="value_s2"),text=f"v(s2)={v[(2)]:.5f}")
            # fig.update_annotations(selector=dict(name="value_s3"),text=f"v(s3)={v[(3)]:.5f}")

            # fig.update_annotations(selector=dict(name="value_s4"),text=f"v(s4)={v[(4)]:.5f}")
            # fig.update_annotations(selector=dict(name="value_s5"),text=f"v(s5)={v[(5)]:.5f}")
            # fig.update_annotations(selector=dict(name="value_s6"),text=f"v(s6)={v[(6)]:.5f}")
            # fig.update_annotations(selector=dict(name="value_s7"),text=f"v(s7)={v[(7)]:.5f}")

            # fig.update_annotations(selector=dict(name="value_s8"),text=f"v(s8)={v[(8)]:.5f}")
            # fig.update_annotations(selector=dict(name="value_s9"),text=f"v(s9)={v[(9)]:.5f}")
            # fig.update_annotations(selector=dict(name="value_s10"),text=f"v(s10)={v[(10)]:.5f}")
            # fig.update_annotations(selector=dict(name="value_s11"),text=f"v(s11)={v[(11)]:.5f}")


            disabled=False

        else:
            disabled=True
      
                
        output1_graph=fig        

        return (output1_graph,disabled,delta,policy_stable_store)



    return no_update,no_update,no_update,no_update

if __name__ == '__main__':
    app.run(
        debug=False,
        port=8051
    )
