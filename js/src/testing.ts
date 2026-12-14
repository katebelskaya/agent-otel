// A scripted model for offline runs of @openai/agents-core. It reports a generation span with the model and
// usage the way the SDK's OpenAI chat model does, so a TracingProcessor sees what it would see in production.

import {
  type Model,
  type ModelRequest,
  type ModelResponse,
  Usage,
  withGenerationSpan,
} from "@openai/agents-core";

export type ScriptedStep = {
  output: ModelResponse["output"];
  inputTokens: number;
  outputTokens: number;
  cachedTokens?: number;
};

export class ScriptedChatModel implements Model {
  readonly name: string;
  private readonly steps: ScriptedStep[];

  constructor(name: string, steps: ScriptedStep[]) {
    this.name = name;
    this.steps = [...steps];
  }

  async getResponse(_request: ModelRequest): Promise<ModelResponse> {
    return withGenerationSpan(
      async (span) => {
        const step = this.steps.shift();
        if (!step) throw new Error(`${this.name}: the script has no response left`);
        span.spanData.usage = {
          input_tokens: step.inputTokens,
          output_tokens: step.outputTokens,
          details: { cached_tokens: step.cachedTokens ?? 0 },
        };
        return {
          usage: new Usage({
            requests: 1,
            inputTokens: step.inputTokens,
            outputTokens: step.outputTokens,
            totalTokens: step.inputTokens + step.outputTokens,
          }),
          output: step.output,
          responseId: `resp-${this.name}-${this.steps.length}`,
        };
      },
      { data: { model: this.name } },
    );
  }

  getStreamedResponse(_request: ModelRequest): AsyncIterable<never> {
    throw new Error("streaming is not scripted");
  }
}
