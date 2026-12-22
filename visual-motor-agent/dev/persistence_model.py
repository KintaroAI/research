"""Task 00292. Adjust the evidence needed for a switch using completed challenges."""
from collections import deque

from confirm_model import decide


class Persistence:
    """A four-win reference keeps the set of observations independent of the gate.

    An attempt starts when a challenger has won twice. Record its outcome after
    two more observations of this key, even if the deployed choice changed.
    """
    def __init__(self,initial=1):
        self.path = initial
        self.streak = 0
        self.recent = deque(maxlen=8)
        self.remaining = 0

    def update(self,frozen,spare,threshold):
        choice = decide(4,0,self.path-1,self.streak,frozen,spare,threshold)
        if self.remaining:
            self.remaining -= 1
            if not self.remaining:
                self.recent.append(int(choice.after+1 != self.path))
        if choice.streak == 2:
            self.remaining = 2
        self.path,self.streak = choice.after+1,choice.streak


class Gate:
    """One instance per ambiguous opening. 0 denotes the base, 1 the spare."""
    def __init__(self,required=4,shortcut=None,*,adaptive=False,initial=1):
        if required not in (1,2,3,4) or shortcut not in (2,3,None):
            raise ValueError("Unknown policy")
        if (shortcut is not None and required != 4) or (adaptive and shortcut != 2):
            raise ValueError("Invalid switching rule")
        self.required,self.shortcut = required,shortcut
        self.monitor = Persistence(initial) if adaptive else None
        self.path = initial
        self.streak = 0
        self.allow = self.support = False

    @property
    def count(self):
        return sum(self.monitor.recent) if self.monitor else 0

    def update(self,cue,frozen,spare,threshold,*,permit=True):
        """Called after the chosen prediction. Freeze the gate within a streak."""
        if not self.streak:
            self.allow = (self.shortcut is not None and permit and
                          (self.monitor is None or self.count >= 3))
            self.support = True
        result = decide(self.required,0,self.path-1,self.streak,frozen,spare,threshold)
        self.support &= cue == 1-self.path
        if self.allow and self.support and result.streak == self.shortcut:
            self.path,self.streak = 1-self.path,0
        else:
            self.path,self.streak = result.after+1,result.streak
        if self.monitor:
            self.monitor.update(frozen,spare,threshold)
