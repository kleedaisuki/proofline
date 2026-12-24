#pragma once

#include <string>
#include <string_view>

namespace proofline::transformation::deploy::decoding {

// The cache belongs to one generation, not to the model. Slots refer to
// execution order: a repeated module instance can occur at several depths.
inline std::string
runtime(std::string_view prefix, bool graph) {
    std::string source = R"PY(class @P@Decode:
    def __init__(self, owner, prompt, steps, window):
        self.position = 0
        self.slot = 0
        self.slots = []
        self.capacity = prompt.size(1) + steps - 1
        if window is not None:
            self.capacity = min(self.capacity, window)
        self.active = (steps > 1 and not owner.training and not @P@torch.is_grad_enabled()
                       and prompt.size(1) < self.capacity)

    def step(self, owner, tokens):
        length = tokens.size(1)
        if not self.active:
            return owner(tokens)
        if length > self.capacity or (self.position and length != self.position + 1):
            # A shifted context changes positions and earlier hidden states.
            self.active = False
            self.discard()
            return owner(tokens)
        self.slot = 0
        output = self.decode(owner, tokens[:, -1:] if self.position else tokens)
        self.position = length
        return output

    def decode(self, owner, tokens):
        return owner(tokens, @P@kv=self)

    def discard(self):
        self.slots.clear()

    def reserve(self, tensor):
        return tensor.@INIT@((tensor.size(0), self.capacity, *tensor.shape[2:]))

    def offset(self, table, length):
        return table[self.position:self.position + length]

    def append(self, key, value):
        index = self.slot
        self.slot = index + 1
        start = self.position
        stop = start + key.size(1)
        if not start:
            # Store rotated keys and the original value heads before GQA expands them.
            keys, values = self.reserve(key), self.reserve(value)
            self.slots.append((keys, values))
        else:
            keys, values = self.slots[index]
        keys[:, start:stop].copy_(key)
        values[:, start:stop].copy_(value)
        if not start:
            return key, value
        return keys[:, :stop], values[:, :stop]

    @property
    def mask(self):
        return None

    @property
    def causal(self):
        # A single query at absolute position t sees all t + 1 populated keys.
        # Dynamo can lift the growing cursor into a SymInt. Branch on
        # the phase so SDPA gets a literal bool, not a symbolic comparison.
        return False if self.position else True
)PY";
    for (std::size_t pos = 0; (pos = source.find("@P@", pos)) != source.npos; pos += prefix.size())
        source.replace(pos, 3, prefix);
    // Padded graph attention reads masked lanes too, so initialize their
    // storage. Compact decoding exposes only populated prefix views.
    for (std::size_t pos = 0; (pos = source.find("@INIT@", pos)) != source.npos;)
        source.replace(pos, 6, graph ? "new_zeros" : "new_empty");
    return source;
}

} // namespace proofline::transformation::deploy::decoding
