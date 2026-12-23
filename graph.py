from typing import TypedDict
from langgraph.graph import StateGraph, START


class Essay(TypedDict):
    topic: str
    content: str | None
    score: float | None


# State
essay = Essay(topic='this is the topic',
              content='this is the content', score=2.2)

# Node  ==> retourne uniquement les champs que le noeud met à jour


def write_essay(essay: Essay):
    return {
        'content': 'update'
    }


def score_essay(essay: Essay):
    return {
        'score': 6
    }


# Start -> write_essay -> score essay
builder = StateGraph(Essay)

builder.add_node(write_essay)
builder.add_node(score_essay)

builder.add_edge(START, 'write_essay')
builder.add_edge('write_essay', 'score_essay')

graph = builder.compile()

state = graph.invoke({
    'topic': 'programming',
    'content': None,
    'score': None
})

print(state)
