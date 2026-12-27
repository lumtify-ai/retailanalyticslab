"""Recording Lumoda's decisions and replaying them in the arms: "the same goods, the same markdown".

In the base run RPT, markdown and manual transfers are recorded with `Recorder`; in an arm run `Replayer` gives the same decision
on the same day. On a day with no record (which cannot happen unless the engine did not call the hook in the base run either) it
raises.
"""

import copy


class Recorder:
    def __init__(self, base):
        self.base = base
        self.record: dict[int, object] = {}

    def __call__(self, view):
        out = self.base(view)
        self.record[int(view.day)] = copy.deepcopy(out)
        return out


class Replayer:
    def __init__(self, record: dict):
        self.record = record

    def __call__(self, view):
        if int(view.day) not in self.record:
            raise KeyError(f"day {view.day}: no decision recorded in the base run")
        return copy.deepcopy(self.record[int(view.day)])
