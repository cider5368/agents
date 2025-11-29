import type {
  UIMessage as ChatMessage,
  StreamTextOnFinishCallback,
  ToolSet
} from "ai";
import { Agent, type AgentContext, type Connection, type WSMessage } from "./";
import {
  MessageType,
  type IncomingMessage,
  type OutgoingMessage
} from "./ai-types";
import { autoTransformMessages } from "./ai-chat-v5-migration";

const decoder = new TextDecoder();

/**
 * The AIChatAgent class extends the base Agent to provide a comprehensive,
 * batteries-included chat experience. It is designed to be a stateful agent that
 * manages chat conversations, persists messages, and handles real-time
 * communication with clients over WebSockets.
 *
 * Key Features:
 * - **Stateful Conversations**: Maintains the state of a conversation by
 *   storing and retrieving messages from a persistent database.
 * - **Real-time Communication**: Uses WebSockets to broadcast messages to all
 *   connected clients, ensuring a synchronized chat experience.
 * - **Message Persistence**: Automatically saves chat messages to a SQL
 *   database, allowing conversations to be resumed across sessions.
 * - **Request Cancellation**: Manages AbortSignals to gracefully cancel
 *   long-running outbound requests when a client disconnects or cancels.
 * - **Extensibility**: Developers can override the `onChatMessage` method to
 *   implement custom logic for handling user messages and generating AI
 *   responses. This is where you would integrate with AI models and tools.
 * - **Automatic Migrations**: Includes utilities to automatically migrate
 *   message formats from previous versions of the AI SDK, ensuring backward
 *   compatibility.
 *
 * @template Env The environment type, which can be used to access environment
 *   variables and secrets.
 * @template State The type for any additional custom state the agent might need.
 */
export class AIChatAgent<Env = unknown, State = unknown> extends Agent<
  Env,
  State
> {
  /**
   * A map that stores AbortController instances for each ongoing chat message
   * request. The key is the message ID, and the value is the AbortController.
   * This allows the agent to cancel long-running operations (e.g., API calls)
   * if the client disconnects or sends a cancellation request.
   */
  private _chatMessageAbortControllers: Map<string, AbortController>;
  /**
   * An in-memory array holding the chat messages for the current conversation.
   * This array is kept in sync with the persisted messages in the database and
   * is used as the context for generating AI responses.
   */
  messages: ChatMessage[];
  constructor(ctx: AgentContext, env: Env) {
    super(ctx, env);
    // On initialization, ensure a database table for storing chat messages
    // exists. This table will be used to persist the conversation history.
    this.sql`create table if not exists cf_ai_chat_agent_messages (
      id text primary key,
      message text not null,
      created_at datetime default current_timestamp
    )`;

    // Retrieve all existing messages from the database.
    const rawMessages = (
      this.sql`select * from cf_ai_chat_agent_messages` || []
    ).map((row) => {
      return JSON.parse(row.message as string);
    });

    // To ensure backward compatibility with older message formats,
    // automatically transform the loaded messages to the latest AI SDK v5
    // format. This allows seamless upgrades without data loss.
    // For more details on the migration, see:
    // https://jhak.im/blog/ai-sdk-migration-handling-previously-saved-messages
    this.messages = autoTransformMessages(rawMessages);

    // Initialize the map to store AbortControllers for handling request
    // cancellations.
    this._chatMessageAbortControllers = new Map();
  }

  private _broadcastChatMessage(message: OutgoingMessage, exclude?: string[]) {
    this.broadcast(JSON.stringify(message), exclude);
  }

  /**
   * Handles incoming WebSocket messages from clients. This method is the core of
   * the real-time communication, parsing messages and routing them to the
   * appropriate handlers based on their type.
   *
   * @param connection The WebSocket connection from which the message was received.
   * @param message The raw WebSocket message, expected to be a JSON string.
   */
  override async onMessage(connection: Connection, message: WSMessage) {
    if (typeof message === "string") {
      let data: IncomingMessage;
      try {
        data = JSON.parse(message) as IncomingMessage;
      } catch (_error) {
        // Silently ignore messages that are not valid JSON.
        // TODO: Implement proper logging with different log levels.
        return;
      }
      if (
        data.type === MessageType.CF_AGENT_USE_CHAT_REQUEST &&
        data.init.method === "POST"
      ) {
        // This block handles a new chat message sent by a user.
        const { body } = data.init;
        const { messages } = JSON.parse(body as string);

        // Ensure incoming messages are in the latest format.
        const transformedMessages = autoTransformMessages(messages);

        // Broadcast the new messages to all clients except the sender,
        // so their UI can be updated in real-time.
        this._broadcastChatMessage(
          {
            messages: transformedMessages,
            type: MessageType.CF_AGENT_CHAT_MESSAGES
          },
          [connection.id]
        );

        // Persist the new messages to the database.
        await this.persistMessages(transformedMessages, [connection.id]);

        // Emit an observability event to indicate a new chat request.
        this.observability?.emit(
          {
            displayMessage: "Chat message request",
            id: data.id,
            payload: {},
            timestamp: Date.now(),
            type: "message:request"
          },
          this.ctx
        );

        // Get an AbortSignal for this request, which can be used to
        // cancel it if the client disconnects.
        const chatMessageId = data.id;
        const abortSignal = this._getAbortSignal(chatMessageId);

        // Wrap the chat handling in a try-catch block to gracefully
        // handle any errors that may occur.
        return this._tryCatchChat(async () => {
          // Call the developer-overridden `onChatMessage` method to get
          // the AI's response.
          const response = await this.onChatMessage(
            async (_finishResult) => {
              // This callback is executed when the stream is complete.
              this._removeAbortController(chatMessageId);

              this.observability?.emit(
                {
                  displayMessage: "Chat message response",
                  id: data.id,
                  payload: {},
                  timestamp: Date.now(),
                  type: "message:response"
                },
                this.ctx
              );
            },
            abortSignal ? { abortSignal } : undefined
          );

          if (response) {
            // If a response is generated, stream it back to the client.
            await this._reply(data.id, response);
          } else {
            // If no response is returned, log a warning and inform
            // the client.
            console.warn(
              `[AIChatAgent] onChatMessage returned no response for chatMessageId: ${chatMessageId}`
            );
            this._broadcastChatMessage(
              {
                body: "No response was generated by the agent.",
                done: true,
                id: data.id,
                type: MessageType.CF_AGENT_USE_CHAT_RESPONSE
              },
              [connection.id]
            );
          }
        });
      }
      if (data.type === MessageType.CF_AGENT_CHAT_CLEAR) {
        // This block handles a request to clear the chat history.
        this._destroyAbortControllers();
        this.sql`delete from cf_ai_chat_agent_messages`;
        this.messages = [];
        this._broadcastChatMessage(
          {
            type: MessageType.CF_AGENT_CHAT_CLEAR
          },
          [connection.id]
        );
      } else if (data.type === MessageType.CF_AGENT_CHAT_MESSAGES) {
        // This block handles a request to synchronize the chat messages,
        // for example, when a client reconnects.
        const transformedMessages = autoTransformMessages(data.messages);
        await this.persistMessages(transformedMessages, [connection.id]);
      } else if (data.type === MessageType.CF_AGENT_CHAT_REQUEST_CANCEL) {
        // This block handles a request to cancel an ongoing chat request.
        this._cancelChatRequest(data.id);
      }
    }
  }

  override async onRequest(request: Request): Promise<Response> {
    return this._tryCatchChat(() => {
      const url = new URL(request.url);
      if (url.pathname.endsWith("/get-messages")) {
        const messages = (
          this.sql`select * from cf_ai_chat_agent_messages` || []
        ).map((row) => {
          return JSON.parse(row.message as string);
        });
        return Response.json(messages);
      }
      return super.onRequest(request);
    });
  }

  private async _tryCatchChat<T>(fn: () => T | Promise<T>) {
    try {
      return await fn();
    } catch (e) {
      throw this.onError(e);
    }
  }

  /**
   * This method is the primary entry point for developers to add their custom
   * chat logic. It is called when a new user message is received. Developers
   * should override this method to process the incoming messages, interact
   * with AI models, and return a response.
   *
   * The base implementation throws an error to remind developers to provide
   * their own logic.
   *
   * @param onFinish A callback function that is executed when the response
   *   stream is fully processed.
   * @param options An object containing additional options, including an
   *   `abortSignal` that can be used to cancel any long-running asynchronous
   *   operations (e.g., API requests to an AI model) if the client disconnects.
   * @returns A `Response` object, typically a streaming response from an AI
   *   model, or `undefined` if no response is generated.
   */
  async onChatMessage(
    // biome-ignore lint/correctness/noUnusedFunctionParameters: overridden later
    onFinish: StreamTextOnFinishCallback<ToolSet>,
    // biome-ignore lint/correctness/noUnusedFunctionParameters: overridden later
    options?: { abortSignal: AbortSignal | undefined }
  ): Promise<Response | undefined> {
    throw new Error(
      "recieved a chat message, override onChatMessage and return a Response to send to the client"
    );
  }

  /**
   * Save messages on the server side
   * @param messages Chat messages to save
   */
  async saveMessages(messages: ChatMessage[]) {
    await this.persistMessages(messages);
  }

  async persistMessages(
    messages: ChatMessage[],
    excludeBroadcastIds: string[] = []
  ) {
    this.sql`delete from cf_ai_chat_agent_messages`;
    for (const message of messages) {
      this.sql`insert into cf_ai_chat_agent_messages (id, message) values (${
        message.id
      },${JSON.stringify(message)})`;
    }
    this.messages = messages;
    this._broadcastChatMessage(
      {
        messages: messages,
        type: MessageType.CF_AGENT_CHAT_MESSAGES
      },
      excludeBroadcastIds
    );
  }

  /**
   * Streams the AI's response back to the client over WebSockets. This method
   * reads from the response body, which is expected to be a Server-Sent Events
   * (SSE) stream, and broadcasts each chunk to the client. It also handles
   * parsing tool calls and text deltas from the stream.
   *
   * @param id The ID of the chat message this reply is for.
   * @param response The response object from the `onChatMessage` method.
   */
  private async _reply(id: string, response: Response) {
    return this._tryCatchChat(async () => {
      if (!response.body) {
        // If there's no response body, send an empty, final message.
        this._broadcastChatMessage({
          body: "",
          done: true,
          id,
          type: MessageType.CF_AGENT_USE_CHAT_RESPONSE
        });
        return;
      }

      const reader = response.body.getReader();
      let fullResponseText = "";
      // Use a map to track tool calls by their ID. This allows us to
      // aggregate the input and output of each tool call before persisting.
      const toolCalls = new Map<
        string,
        {
          type: string;
          state: string;
          toolCallId: string;
          toolName: string;
          input?: unknown;
          output?: unknown;
          isError?: boolean;
          errorText?: string;
        }
      >();
      try {
        while (true) {
          const { done, value } = await reader.read();
          if (done) {
            // When the stream is finished, send a final "done" message.
            this._broadcastChatMessage({
              body: "",
              done: true,
              id,
              type: MessageType.CF_AGENT_USE_CHAT_RESPONSE
            });
            break;
          }

          const chunk = decoder.decode(value);
          // The stream is expected to be in the AI SDK's SSE format.
          // Each chunk may contain multiple lines, so we process them one by one.
          const lines = chunk.split("\n");
          for (const line of lines) {
            if (line.startsWith("data: ") && line !== "data: [DONE]") {
              try {
                // Remove the "data: " prefix and parse the JSON payload.
                const data = JSON.parse(line.slice(6));

                switch (data.type) {
                  // 'tool-input-available' indicates the AI has decided to
                  // call a tool. We store the input and tool details.
                  case "tool-input-available": {
                    const { toolCallId, toolName, input } = data;
                    toolCalls.set(toolCallId, {
                      toolCallId,
                      toolName,
                      input,
                      type: toolName ? `tool-${toolName}` : "dynamic-tool",
                      state: "input-available"
                    });
                    break;
                  }

                  // 'tool-output-available' indicates the tool has finished
                  // executing. We update our record with the output.
                  case "tool-output-available": {
                    const { toolCallId, output, isError, errorText } = data;
                    const toolPart = toolCalls.get(toolCallId);
                    if (toolPart)
                      toolCalls.set(toolCallId, {
                        ...toolPart,
                        output,
                        isError,
                        errorText,
                        state: "output-available"
                      });
                    break;
                  }

                  // 'error' indicates a non-tool-related error occurred.
                  case "error": {
                    this._broadcastChatMessage({
                      error: true,
                      body: data.errorText ?? JSON.stringify(data),
                      done: false,
                      id,
                      type: MessageType.CF_AGENT_USE_CHAT_RESPONSE
                    });
                    return;
                  }

                  // 'text-delta' contains a chunk of the AI's text response.
                  // We accumulate these to form the full response.
                  case "text-delta": {
                    if (data.delta) fullResponseText += data.delta;
                    break;
                  }
                }

                // Forward the raw SSE data to the client so it can
                // update its UI with the latest information.
                this._broadcastChatMessage({
                  body: JSON.stringify(data),
                  done: false,
                  id,
                  type: MessageType.CF_AGENT_USE_CHAT_RESPONSE
                });
              } catch (_e) {
                // Silently ignore any lines that aren't valid JSON.
              }
            }
          }
        }
      } finally {
        reader.releaseLock();
      }

      // Once the stream is complete, we construct the final assistant
      // message, including all tool calls and the full text response.
      const messageParts: ChatMessage["parts"] = [];

      Array.from(toolCalls.values()).forEach((t) => {
        messageParts.push(t as ChatMessage["parts"][number]);
      });

      if (fullResponseText.trim()) {
        messageParts.push({ type: "text", text: fullResponseText });
      }

      // Only persist the message if it has content (either text or tool calls).
      if (messageParts.length > 0) {
        await this.persistMessages([
          ...this.messages,
          {
            id: `assistant_${Date.now()}_${Math.random().toString(36).slice(2, 11)}`,
            role: "assistant",
            parts: messageParts
          }
        ]);
      }
    });
  }

  /**
   * Retrieves the `AbortSignal` for a given message ID. If an `AbortController`
   * does not already exist for the ID, a new one is created and stored. This
   * allows the agent to gracefully cancel operations associated with a specific
   * chat request if the client disconnects or sends a cancellation message.
   *
   * @param id The ID of the chat message.
   * @returns The `AbortSignal` for the message, or `undefined` if the ID is
   *   not a string.
   */
  private _getAbortSignal(id: string): AbortSignal | undefined {
    if (typeof id !== "string") {
      return undefined;
    }

    if (!this._chatMessageAbortControllers.has(id)) {
      this._chatMessageAbortControllers.set(id, new AbortController());
    }

    return this._chatMessageAbortControllers.get(id)?.signal;
  }

  /**
   * Removes the `AbortController` for a given message ID from the in-memory
   * map. This should be called after a chat request has completed or been
   * successfully cancelled to prevent memory leaks.
   *
   * @param id The ID of the chat message.
   */
  private _removeAbortController(id: string) {
    this._chatMessageAbortControllers.delete(id);
  }

  /**
   * Triggers the `AbortSignal` for a given message ID, effectively cancelling
   * any operations that are listening to it. This is called when a client
   * explicitly requests to cancel an ongoing chat response.
   *
   * @param id The ID of the chat message to cancel.
   */
  private _cancelChatRequest(id: string) {
    if (this._chatMessageAbortControllers.has(id)) {
      const abortController = this._chatMessageAbortControllers.get(id);
      abortController?.abort();
    }
  }

  /**
   * Aborts all ongoing chat requests. This is useful for cleaning up all
   * pending operations when the agent is being shut down or reset.
   */
  private _destroyAbortControllers() {
    for (const controller of this._chatMessageAbortControllers.values()) {
      controller?.abort();
    }
    this._chatMessageAbortControllers.clear();
  }

  /**
   * When the DO is destroyed, cancel all pending requests
   */
  async destroy() {
    this._destroyAbortControllers();
    await super.destroy();
  }
}
