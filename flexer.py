import random
from engine import Value

class Neuron :

    def __init__(self, nin):
        self.w = [Value(random.uniform(-1, 1)) for _ in range(nin)]
        self.b = Value(random.uniform(-1, 1))

    def __call__(self,x):
        act = sum((xi*wi for xi, wi in zip(x, self.w)), self.b)
        return act.tanh()
        

    def parameters (self) :
        return self.w + [self.b]

class Layer :

    def __init__(self, nin, nout):
        self.neurons = [Neuron(nin) for _ in range(nout)]


    def __call__(self, x):
        outs = [n(x) for n in self.neurons]
        return outs[0] if len(outs)==1 else outs

    def parameters (self) :
        return [p for n in self.neurons for p in n.parameters()]


class MLP :
    def __init__(self, nin, nouts):
        sz = [nin] + nouts
        self.layers = [Layer(sz[i], sz[i+1]) for i in range(len(nouts))]

    def __call__(self, x):
        for layer in self.layers :
            x = layer(x)
        return x

    def parameters (self) :
        return [p for l in self.layers for p in l.parameters()]


class Trainer :

    def __init__ (self, mlp, data, targets) :
        self.mlp = mlp
        self.data = data
        self.targets = targets
        self._ypreds = []
        self.loss = []

    def train (self, iterations=1, learning_rate=0.01) :

        for i in range(iterations) :
            self._ypreds = [self.mlp(x) for x in self.data]
            _loss = sum((yp-yt)**2 for yp, yt in zip(self._ypreds, self.targets))
            # print(self._ypreds)

            self.loss.append((i, _loss.data))
            for p in self.mlp.parameters() :
                p.grad = 0.0
            _loss.backward()

            # learning_rate = learning_rate if (len(self.loss)<=1 or self.loss[len(self.loss)-1]>self.loss[len(self.loss)-2]) else -learning_rate 
            for p in self.mlp.parameters() :
                p.data += -learning_rate * p.grad

    def getloss (self) :
        loss = sum((yp-yt)**2 for yp, yt in zip(self._ypreds, self.targets))
        return loss
