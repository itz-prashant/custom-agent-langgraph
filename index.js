import readline from "node:readline/promises";
import { ChatGroq } from "@langchain/groq";
import { MemorySaver, MessagesAnnotation, StateGraph } from "@langchain/langgraph";
import { ToolNode } from "@langchain/langgraph/prebuilt";
import { TavilySearch } from "@langchain/tavily";
import { threadId } from "node:worker_threads";

/**
 * 1. Define node function
 * 2. Build the graph
 * 3. Compile and invoke the graph
 */

const checkpointer = new MemorySaver()

// Initialize tool
const tool = new TavilySearch({
  apiKey: process.env.TAVILY_API_KEY,
  maxResults: 3,
  topic: "general",
  // includeAnswer: false,
  // includeRawContent: false,
  // includeImages: false,
  // includeImageDescriptions: false,
  // searchDepth: "basic",
  // timeRange: "day",
  // includeDomains: [],
  // excludeDomains: [],
});

const tools = [tool];
const toolNode = new ToolNode(tools);

// Initialize the LLM
const llm = new ChatGroq({
    model: "openai/gpt-oss-120b", //"llama-3.3-70b-versatile"
    temperature: 0,
    maxRetries: 2,
    apiKey: process.env.GROQ_API_KEY
}).bindTools(tools);

async function callModel(state) {
  // call the llm using Api's
  console.log("calling LLM")

  const response = await llm.invoke(state.messages)
// console.log('res',response)
  return {messages: [response]};
}

function shouldContinue(state){

    const lastMessage = state.messages[state.messages.length - 1]

    if(lastMessage.tool_calls.length > 0){
        return "tools"
    }

    return "__end__"
}

/**
 * Build the graph
*/

const workflow = new StateGraph(MessagesAnnotation)
  .addNode("agent", callModel)
  .addNode('tools', toolNode)
  .addEdge("__start__", "agent")
  .addEdge("tools", "agent")
  .addConditionalEdges("agent", shouldContinue)

/**
 * Compile the graph
*/  

const app = workflow.compile({checkpointer})
  
async function main() {
  const rl = readline.createInterface({
    input: process.stdin,
    output: process.stdout,
  });

  while (true) {
    const userInput = await rl.question("You: ");

    if (userInput == "bye") {
      break;
    }

    const finalState = await app.invoke({
        messages: [{role: 'user', content: userInput}]
    }, {configurable: {thread_id: "1"}})

    const lastMessage = finalState.messages[finalState.messages.length - 1]

    console.log('Ai: ', lastMessage.content)
  }

  rl.close();
}

main()