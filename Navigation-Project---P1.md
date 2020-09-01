I started with the DQN model that we created earlier in the course.  This is comprised of ```dqn_agent.py``` and a ```model.py``` file.  I started with the default hyperparameters as below:
```
BUFFER_SIZE = int(1e5)  # replay buffer size
BATCH_SIZE = 64         # minibatch size
GAMMA = 0.99            # discount factor
TAU = 1e-3              # for soft update of target parameters
LR = 5e-4               # learning rate 
UPDATE_EVERY = 2        # how often to update the network
```
The QNetwork model is comprised of three fully connected layers with ReLU activation between both the first and second layers:
```
class QNetwork(nn.Module):
    """Actor (Policy) Model."""

    def __init__(self, state_size, action_size, seed, fc1_units=64, fc2_units=64):
        """Initialize parameters and build model.
        Params
        ======
            state_size (int): Dimension of each state
            action_size (int): Dimension of each action
            seed (int): Random seed
            fc1_units (int): Number of nodes in first hidden layer
            fc2_units (int): Number of nodes in second hidden layer
        """
        super(QNetwork, self).__init__()
        self.seed = torch.manual_seed(seed)
        self.fc1 = nn.Linear(state_size, fc1_units)
        self.fc2 = nn.Linear(fc1_units, fc2_units)
        self.fc3 = nn.Linear(fc2_units, action_size)

    def forward(self, state):
        """Build a network that maps state -> action values."""
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        return self.fc3(x)
```
I used values of 64 for both the hidden layers.


```
Episode 100	Average Score: 1.00
Episode 200	Average Score: 4.52
Episode 300	Average Score: 8.26
Episode 400	Average Score: 9.80
Episode 500	Average Score: 11.98
Episode 572	Average Score: 13.00
Environment solved in 472 episodes!	Average Score: 13.00
```
![](https://github.com/kejohns19/Udacity_DRLN/blob/master/images/learning_rate_mse_dqn.png?raw=true)

Changing batch size from 64 to 32:
```
Episode 100	Average Score: 0.90
Episode 200	Average Score: 3.45
Episode 300	Average Score: 7.80
Episode 400	Average Score: 10.53
Episode 465	Average Score: 13.00
Environment solved in 365 episodes!	Average Score: 13.00
```
![](https://github.com/kejohns19/Udacity_DRLN/blob/master/images/learning_rate_mse_dqn_bs32.png?raw=true)

Using Smoothed L1 loss instead of MSE ```loss = F.smooth_l1_loss(Q_expected, Q_targets)```
```
Episode 100	Average Score: 0.53
Episode 200	Average Score: 4.72
Episode 300	Average Score: 7.23
Episode 400	Average Score: 10.27
Episode 500	Average Score: 12.95
Episode 502	Average Score: 13.13
Environment solved in 402 episodes!	Average Score: 13.13
```
![](https://github.com/kejohns19/Udacity_DRLN/blob/master/images/learning_rate_mse_dqn_smoothed_L1.png?raw=true)

Finally I updated the DQN agent to Double DQN Learning by inserting the following code in the learn function for the agent:
```
        #################Updates for Double DQN learning###########################
        self.qnetwork_local.eval()
        with torch.no_grad():
            actions_q_local = self.qnetwork_local(next_states).detach().max(1)[1].unsqueeze(1).long()
            Q_targets_next = self.qnetwork_target(next_states).gather(1,actions_q_local)
        self.qnetwork_local.train()
        ############################################################################

        # Compute Q targets for current states 
        Q_targets = rewards + (gamma * Q_targets_next * (1 - dones))
        
        # Get expected Q values from local model
        Q_expected = self.qnetwork_local(states).gather(1, actions)

        # Compute loss
        loss = F.mse_loss(Q_expected, Q_targets)
```
