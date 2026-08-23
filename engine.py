import math
class Value :
    def __init__(self, data, _children = (), _op = '', label = ''):
        self.data = data
        self.grad = 0.0
        self._op = _op
        self._prev = set(_children)
        self.label = label
        self._backward = lambda : None

    def __repr__(self):
        return f"Value(data={self.data}, grad={self.grad})"

    def __add__ (self, other) :
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, _children=(self, other), _op = "+")
        def _backward () :
            self.grad += 1.0 * out.grad
            other.grad += 1.0 * out.grad
        out._backward = _backward
        return out

    def __mul__ (self, other) : 
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data*other.data, _children=(self, other), _op ="*")
        def _backward () :
            self.grad += other.data * out.grad 
            other.grad += self.data * out.grad 
        out._backward = _backward
        return out

    def __pow__(self, other):
        assert isinstance(other, (int,float))
        out = Value(self.data**other, _children=(self,), _op=f"**{other}")
        def _backward () :
            self.grad += (other * (self.data ** (other-1))) * out.grad
        out._backward = _backward
        return out

    def __radd__(self, other):
        return self + other
    
    def __rmul__ (self, other) :
        return self * other

    def __truediv__(self, other):
        return self * other**-1

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return other + (-self)

    def __rtruediv__(self, other):
        return other * self**(-1)

    def tanh (self) :
        x = self.data
        t = (math.exp(2*x) - 1)/(math.exp(2*x) + 1)
        out = Value(t, _children = (self,), _op="tanh")
        def _backward () :
            self.grad += (1 - t**2) * out.grad
        out._backward = _backward
        return out

    def exp (self) :
        x = self.data 
        out = Value(math.exp(x), _children=(self,), _op='exp')
        def _backward ():
            self.grad += out.data*out.grad
        out._backward = _backward
        return out

    def backward (self) :
        topo = []
        visited = set()
        def build_topo (v) :
            if v not in visited :
                visited.add(v)
                for child in v._prev :
                    build_topo(child)
                topo.append(v)

        build_topo(self)
        self.grad = 1.0
        for node in reversed(topo) :
            node._backward()