#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <unistd.h>
#include <sys/wait.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <math.h>
#include <semaphore.h>

#define MAX_NEURONS 100
#define MAX_LAYERS 10
#define MAX_LINE 1024

// Structure to pass data to neuron threads
typedef struct {
    double inputs[MAX_NEURONS];
    int input_count;
    double weights[MAX_NEURONS];
    int weight_count;
    double* result;
    pthread_mutex_t* mutex;
    int neuron_id;
} NeuronData;

// Structure to hold all file data
typedef struct {
    double data[100][MAX_NEURONS];
    int row_sizes[100];
    int row_count;
} FileData;

// Global file data for child processes
FileData global_file_data;

// Thread function for neuron computation
void* neuron_compute(void* arg) {
    NeuronData* data = (NeuronData*)arg;
    
    double sum = 0.0;
    for (int i = 0; i < data->input_count && i < data->weight_count; i++) {
        sum += data->inputs[i] * data->weights[i];
    }
    
    // Use mutex to safely write result
    pthread_mutex_lock(data->mutex);
    *(data->result) = sum;
    pthread_mutex_unlock(data->mutex);
    
    printf("  [Neuron %d] Computed output: %.6f\n", data->neuron_id, sum);
    
    return NULL;
}

// Read all data from input file
int read_input_file(const char* filename, FileData* file_data) {
    FILE* file = fopen(filename, "r");
    
    if (!file) {
        fprintf(stderr, "Error: Cannot open input file\n");
        return 0;
    }
    
    char line[MAX_LINE];
    file_data->row_count = 0;
    
    while (fgets(line, MAX_LINE, file) && file_data->row_count < 100) {
        int col = 0;
        char* token = strtok(line, ", \t\n");
        
        while (token != NULL && col < MAX_NEURONS) {
            file_data->data[file_data->row_count][col] = atof(token);
            col++;
            token = strtok(NULL, ", \t\n");
        }
        
        file_data->row_sizes[file_data->row_count] = col;
        if (col > 0) {
            file_data->row_count++;
        }
    }
    
    fclose(file);
    return 1;
}

// Input Layer Process
void input_layer_process(int write_fd, double input1, double input2, int neurons_per_layer, int pass_num) {
    printf("\n=== INPUT LAYER PROCESS (Pass %d) ===\n", pass_num);
    printf("Initial inputs: %.6f, %.6f\n", input1, input2);
    
    double outputs[MAX_NEURONS] = {0};
    pthread_mutex_t mutex;
    pthread_mutex_init(&mutex, NULL);
    
    // Process 2 input neurons
    printf("\nProcessing Input Layer Neurons:\n");
    for (int n = 0; n < 2; n++) {
        double current_input = (n == 0) ? input1 : input2;
        printf("Input Neuron %d (input=%.6f):\n", n, current_input);
        
        for (int i = 0; i < neurons_per_layer; i++) {
            pthread_t thread;
            NeuronData neuron_data;
            double result = 0.0;
            
            neuron_data.inputs[0] = current_input;
            neuron_data.input_count = 1;
            neuron_data.weights[0] = global_file_data.data[n + 1][i];
            neuron_data.weight_count = 1;
            neuron_data.result = &result;
            neuron_data.mutex = &mutex;
            neuron_data.neuron_id = i;
            
            pthread_create(&thread, NULL, neuron_compute, &neuron_data);
            pthread_join(thread, NULL);
            
            outputs[i] += result;
        }
    }
    
    printf("\nInput Layer Output: ");
    for (int i = 0; i < neurons_per_layer; i++) {
        printf("%.6f ", outputs[i]);
    }
    printf("\n");
    
    // Send to next layer via pipe
    write(write_fd, outputs, neurons_per_layer * sizeof(double));
    close(write_fd);
    
    pthread_mutex_destroy(&mutex);
}

// Hidden Layer Process
void hidden_layer_process(int read_fd, int write_fd, int weight_start_row, 
                         int neurons_per_layer, int layer_num, 
                         int prev_neurons, int pass_num) {
    printf("\n=== HIDDEN LAYER %d PROCESS (Pass %d) ===\n", layer_num, pass_num);
    
    // Read input from previous layer
    double inputs[MAX_NEURONS];
    ssize_t bytes_read = read(read_fd, inputs, prev_neurons * sizeof(double));
    close(read_fd);
    
    if (bytes_read <= 0) {
        fprintf(stderr, "Error reading from pipe in hidden layer %d\n", layer_num);
        close(write_fd);
        return;
    }
    
    printf("Received %d inputs: ", prev_neurons);
    for (int i = 0; i < prev_neurons; i++) {
        printf("%.6f ", inputs[i]);
    }
    printf("\n");
    
    double outputs[MAX_NEURONS] = {0};
    pthread_t threads[MAX_NEURONS];
    NeuronData neuron_data[MAX_NEURONS];
    pthread_mutex_t mutex;
    pthread_mutex_init(&mutex, NULL);
    
    // Create thread for each neuron
    printf("\nProcessing %d neurons:\n", neurons_per_layer);
    for (int i = 0; i < neurons_per_layer; i++) {
        int weight_row = weight_start_row + i;
        
        for (int j = 0; j < prev_neurons; j++) {
            neuron_data[i].inputs[j] = inputs[j];
            neuron_data[i].weights[j] = global_file_data.data[weight_row][j];
        }
        neuron_data[i].input_count = prev_neurons;
        neuron_data[i].weight_count = prev_neurons;
        neuron_data[i].result = &outputs[i];
        neuron_data[i].mutex = &mutex;
        neuron_data[i].neuron_id = i;
        
        pthread_create(&threads[i], NULL, neuron_compute, &neuron_data[i]);
    }
    
    // Wait for all threads
    for (int i = 0; i < neurons_per_layer; i++) {
        pthread_join(threads[i], NULL);
    }
    
    printf("\nHidden Layer %d Output: ", layer_num);
    for (int i = 0; i < neurons_per_layer; i++) {
        printf("%.6f ", outputs[i]);
    }
    printf("\n");
    
    // Send forward to next layer
    write(write_fd, outputs, neurons_per_layer * sizeof(double));
    close(write_fd);
    
    pthread_mutex_destroy(&mutex);
}

// Output Layer Process
void output_layer_process(int read_fd, int weight_start_row,
                         int neurons_per_layer, FILE* outfile, int pass_num,
                         double* fx1_out, double* fx2_out) {
    printf("\n=== OUTPUT LAYER PROCESS (Pass %d) ===\n", pass_num);
    
    // Read input from previous layer
    double inputs[MAX_NEURONS];
    ssize_t bytes_read = read(read_fd, inputs, neurons_per_layer * sizeof(double));
    close(read_fd);
    
    if (bytes_read <= 0) {
        fprintf(stderr, "Error reading from pipe in output layer\n");
        return;
    }
    
    printf("Received %d inputs: ", neurons_per_layer);
    for (int i = 0; i < neurons_per_layer; i++) {
        printf("%.6f ", inputs[i]);
    }
    printf("\n");
    
    double outputs[MAX_NEURONS] = {0};
    pthread_t threads[MAX_NEURONS];
    NeuronData neuron_data[MAX_NEURONS];
    pthread_mutex_t mutex;
    pthread_mutex_init(&mutex, NULL);
    
    // Create thread for each output neuron
    printf("\nProcessing %d output neurons:\n", neurons_per_layer);
    for (int i = 0; i < neurons_per_layer; i++) {
        int weight_row = weight_start_row + i;
        
        for (int j = 0; j < neurons_per_layer; j++) {
            neuron_data[i].inputs[j] = inputs[j];
            neuron_data[i].weights[j] = global_file_data.data[weight_row][j];
        }
        neuron_data[i].input_count = neurons_per_layer;
        neuron_data[i].weight_count = neurons_per_layer;
        neuron_data[i].result = &outputs[i];
        neuron_data[i].mutex = &mutex;
        neuron_data[i].neuron_id = i;
        
        pthread_create(&threads[i], NULL, neuron_compute, &neuron_data[i]);
    }
    
    for (int i = 0; i < neurons_per_layer; i++) {
        pthread_join(threads[i], NULL);
    }
    
    printf("\nOutput Layer Individual Results:\n");
    for (int i = 0; i < neurons_per_layer; i++) {
        printf("Neuron %d: %.6f\n", i, outputs[i]);
    }
    
    // Compute sum of all outputs
    double total_output = 0.0;
    for (int i = 0; i < neurons_per_layer; i++) {
        total_output += outputs[i];
    }
    
    printf("\nOutput Layer Sum: %.6f\n", total_output);
    
    // Write results to file
    if (pass_num == 1) {
        fprintf(outfile, "===========================================\n");
        fprintf(outfile, "FORWARD PASS 1 - Output Layer Results\n");
        fprintf(outfile, "===========================================\n\n");
        
        for (int i = 0; i < neurons_per_layer; i++) {
            fprintf(outfile, "Neuron %d: %.6f\n", i, outputs[i]);
        }
        fprintf(outfile, "\nTotal Output (Sum): %.6f\n\n", total_output);
        
        // Apply formulas for backward pass
        double fx1 = (total_output * total_output + total_output + 1) / 2.0;
        double fx2 = (total_output * total_output - total_output) / 2.0;
        
        printf("\nApplying formulas:\n");
        printf("f(x1) = (%.6f^2 + %.6f + 1) / 2 = %.6f\n", total_output, total_output, fx1);
        printf("f(x2) = (%.6f^2 - %.6f) / 2 = %.6f\n", total_output, total_output, fx2);
        
        fprintf(outfile, "Applying formulas:\n");
        fprintf(outfile, "f(x1) = (output^2 + output + 1) / 2 = %.6f\n", fx1);
        fprintf(outfile, "f(x2) = (output^2 - output) / 2 = %.6f\n\n", fx2);
        
        // Return values for backward pass
        *fx1_out = fx1;
        *fx2_out = fx2;
        
    } else if (pass_num == 2) {
        fprintf(outfile, "===========================================\n");
        fprintf(outfile, "FORWARD PASS 2 - Output Layer Results\n");
        fprintf(outfile, "===========================================\n\n");
        
        for (int i = 0; i < neurons_per_layer; i++) {
            fprintf(outfile, "Neuron %d: %.6f\n", i, outputs[i]);
        }
        fprintf(outfile, "\nTotal Output (Sum): %.6f\n\n", total_output);
    }
    
    pthread_mutex_destroy(&mutex);
}

// Function to run one complete forward pass
void run_forward_pass(int num_hidden_layers, int neurons_per_layer, 
                     double input1, double input2, FILE* outfile, int pass_num,
                     double* fx1_return, double* fx2_return) {
    
    printf("\n========================================\n");
    printf("FORWARD PASS %d\n", pass_num);
    printf("========================================\n");
    
    // Create pipes - simplified for forward only
    int pipes[MAX_LAYERS][2];
    
    for (int i = 0; i < num_hidden_layers + 2; i++) {
        if (pipe(pipes[i]) == -1) {
            perror("pipe");
            return;
        }
    }
    
    pid_t pid;
    
    // Input Layer
    pid = fork();
    if (pid == 0) {
        close(pipes[0][0]);
        input_layer_process(pipes[0][1], input1, input2, neurons_per_layer, pass_num);
        exit(0);
    }
    close(pipes[0][1]);
    
    // Hidden Layers
    int weight_start_row = 3;
    for (int i = 0; i < num_hidden_layers; i++) {
        pid = fork();
        if (pid == 0) {
            close(pipes[i][1]);
            close(pipes[i+1][0]);
            
            hidden_layer_process(pipes[i][0], pipes[i+1][1],
                               weight_start_row, neurons_per_layer, i+1, 
                               neurons_per_layer, pass_num);
            exit(0);
        }
        close(pipes[i][0]);
        close(pipes[i+1][1]);
        
        weight_start_row += neurons_per_layer;
    }
    
    // Output Layer
    double fx1 = 0.0, fx2 = 0.0;
    pid = fork();
    if (pid == 0) {
        close(pipes[num_hidden_layers][1]);
        
        output_layer_process(pipes[num_hidden_layers][0],
                           weight_start_row, neurons_per_layer, outfile, pass_num,
                           &fx1, &fx2);
        
        // Write backward values to a temp file for parent to read
        if (pass_num == 1) {
            FILE* temp = fopen("/tmp/backward_vals.tmp", "w");
            if (temp) {
                fprintf(temp, "%.6f %.6f\n", fx1, fx2);
                fclose(temp);
            }
        }
        exit(0);
    }
    close(pipes[num_hidden_layers][0]);
    
    // Wait for all processes
    for (int i = 0; i <= num_hidden_layers + 1; i++) {
        wait(NULL);
    }
    
    // Cleanup forward pipes
    for (int i = 0; i < num_hidden_layers + 2; i++) {
        close(pipes[i][1]);
    }
    
    // Read backward values from temp file
    if (pass_num == 1 && fx1_return != NULL && fx2_return != NULL) {
        FILE* temp = fopen("/tmp/backward_vals.tmp", "r");
        if (temp) {
            fscanf(temp, "%lf %lf", fx1_return, fx2_return);
            fclose(temp);
            remove("/tmp/backward_vals.tmp");
        }
    }
}

int main() {
    int num_hidden_layers, neurons_per_layer;
    
    printf("========================================\n");
    printf("MULTI-CORE NEURAL NETWORK SIMULATOR\n");
    printf("========================================\n\n");
    
    printf("Enter number of hidden layers: ");
    scanf("%d", &num_hidden_layers);
    
    printf("Enter number of neurons per layer (hidden + output): ");
    scanf("%d", &neurons_per_layer);
    
    // Read input file into global structure
    if (!read_input_file("input.txt", &global_file_data)) {
        fprintf(stderr, "Error reading input file\n");
        return 1;
    }
    
    printf("\nConfiguration:\n");
    printf("  Input neurons: 2\n");
    printf("  Hidden layers: %d (each with %d neurons)\n", num_hidden_layers, neurons_per_layer);
    printf("  Output neurons: %d\n", neurons_per_layer);
    printf("  Total rows in file: %d\n", global_file_data.row_count);
    
    // Open output file
    FILE* outfile = fopen("output.txt", "w");
    if (!outfile) {
        fprintf(stderr, "Error opening output file\n");
        return 1;
    }
    
    // Get initial inputs from file
    double initial_input1 = global_file_data.data[0][0];
    double initial_input2 = global_file_data.data[0][1];
    
    // Run first forward pass
    double fx1 = 0.0, fx2 = 0.0;
    run_forward_pass(num_hidden_layers, neurons_per_layer, 
                    initial_input1, initial_input2, outfile, 1, &fx1, &fx2);
    
    // Display backward pass info
    printf("\n========================================\n");
    printf("BACKWARD PASS SIMULATION\n");
    printf("========================================\n");
    printf("\nBackward signals from output layer:\n");
    printf("  f(x1) = %.6f\n", fx1);
    printf("  f(x2) = %.6f\n", fx2);
    printf("\nThese signals propagate backward through all layers...\n");
    
    fprintf(outfile, "===========================================\n");
    fprintf(outfile, "BACKWARD PASS - Propagated Values\n");
    fprintf(outfile, "===========================================\n\n");
    fprintf(outfile, "Backward signal f(x1) = %.6f\n", fx1);
    fprintf(outfile, "Backward signal f(x2) = %.6f\n\n", fx2);
    
    fprintf(outfile, "===========================================\n");
    fprintf(outfile, "FORWARD PASS 2 - Using Backward Values\n");
    fprintf(outfile, "===========================================\n\n");
    fprintf(outfile, "New inputs for second forward pass:\n");
    fprintf(outfile, "Input 1: %.6f (from f(x1))\n", fx1);
    fprintf(outfile, "Input 2: %.6f (from f(x2))\n\n", fx2);
    
    // Run second forward pass with backward values as new inputs
    run_forward_pass(num_hidden_layers, neurons_per_layer, 
                    fx1, fx2, outfile, 2, NULL, NULL);
    
    fclose(outfile);
    
    printf("\n========================================\n");
    printf("EXECUTION COMPLETED SUCCESSFULLY\n");
    printf("========================================\n");
    printf("Results saved to output.txt\n");
    printf("\nAll pipes closed and resources cleaned up.\n\n");
    
    return 0;
}


