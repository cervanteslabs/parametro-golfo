

# Golfo Lab modification. Shared training-only tables, two snapshots, one training trajectory.
class SnapshotBlend(Gen27W7NGJForCausalLM):
    def __init__(self,config):
        super().__init__(config)
        self.previous=Gen27W7NGJForCausalLM(config)
        self.shared_names=[k for k in self.previous._buffers if k.startswith("ng_") or k in ("corpus","invalid_bpe","offset","position")]
        for k in self.shared_names:
            self.previous._buffers.pop(k)

    def forward(self,input_ids,labels=None,**kwargs):
        now=super().forward(input_ids=input_ids).logits
        for k in self.shared_names:
            self.previous._buffers[k]=self._buffers[k]
            self.previous._non_persistent_buffers_set.add(k)
        self.previous._admissible=self._admissible
        old=self.previous(input_ids=input_ids).logits
        lp=torch.logaddexp(now+math.log(.9),old+math.log(.1))
        lp=lp-lp.logsumexp(-1,keepdim=True)
        loss=None if labels is None else F.nll_loss(lp[:,:-1].reshape(-1,lp.size(-1)),labels[:,1:].reshape(-1))
        return CausalLMOutput(loss=loss,logits=lp)

SnapshotBlend.register_for_auto_class("AutoModelForCausalLM")
