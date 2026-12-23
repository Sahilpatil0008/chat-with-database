"""A stand-in for TrainedModel that replays scripted answers."""


class FakeModel:
    label = "fake-model"

    def __init__(self, *replies):
        self.replies, self.prompts, self.usage = list(replies), [], None

    def structured(self, system, user, schema, purpose):
        self.prompts.append(user)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        self.usage.record(self.label, 10, 5, purpose)
        return schema.model_validate(reply)
