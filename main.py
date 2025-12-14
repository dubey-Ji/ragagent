from sentence_transformers import SentenceTransformer, util

model = SentenceTransformer('all-MiniLM-L6-v2')

knowledge_base = ['Space is a place where their is no air', 'Dinosaurs where not real they have made it', 'My favorite food is chinese']
kb_vectors = model.encode(knowledge_base)
# print(knowledge_base)

THRESHOLD = 0.5

def retrieve(query):
    query_vectors = model.encode(query)
    scores = util.cos_sim(query_vectors, kb_vectors)
    return scores

def ask_bot(user_query):
    scores = retrieve(user_query)
    if scores[0][scores.argmax()] < 0.5:
        return "Currently I don't have knowledge for this"
    else:
        best_sentence = knowledge_base[scores.argmax()]
        return f"Based on my knowledge base: {best_sentence}"
    
print(ask_bot("can dinasours fly in space"))


# # def generate_response(user_query, retrieved_info):
# #     return f"Based on my knowledge base: {retrieved_info}"

# user_query = "tell me about dinosaurs"
# score = retrieve(user_query)
# if score < 0.2:
#     print("Currently I don't have knowledge for this")
# else:
#     print("Sentence")
# print(generate_response(user_query, best_sentence))

# print(kb_vectors)


# You are an helpful AI assistant
# You have to answers users query
# RULE 1: You have answer user query based on the context recieved.
# RULE 2: For any user query if you don't recieve context simple say: Currently I don't have knowledge for this
    