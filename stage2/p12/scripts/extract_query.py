"""The template and exact media boundary used by the historical blind readout."""
import torch

DESCRIPTION = ("Describe only supported sound attributes as a JSON array of objects with attribute "
               "and value keys. Allowed attributes: material, action, reaction, class, object.")

def prompt_tokens(tokenizer):
    sentinel = "P11_UNIQUE_MEDIA_CARRIER"
    chat = tokenizer.apply_chat_template([{"role":"user","content":sentinel+"\n"+DESCRIPTION}],
                                         tokenize=False,add_generation_prompt=True)
    if chat.count(sentinel)!=1:
        raise ValueError("Missing frozen chat carrier")
    before,after = chat.split(sentinel)
    return tuple(torch.tensor(tokenizer.encode(string, add_special_tokens=False), device="cuda")
                 for string in (before+"<|media_start|>","<|media_end|>"+after))
