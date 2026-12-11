/**
 * @file simulator.tpp
 * @author Maria Teresa Cazzola 
 * @brief definitions of class simulator methods
 * @date 2025-04-11
 * 
 * @copyright Copyright (c) 2025
 * 
 */

#include "simulator.hpp"

template<int dim>
inline PICsimulator::Simulator<dim>::Simulator(Config & c, const Domain::DomainData<dim> &domain_data_):
seed(c.seed),
dt(c.dt),
nt(c.n_timesteps),
species(c.multispecies_file, c.multispecies_name, domain_data_.volume()),
n_species(species.n_species()),
grid_refinement(c.grid_refinement),
mapping(1), 
dof_handler(triangulation),
particle_handlers(n_species),
domain_data(domain_data_),
collision_handler(this),
field_solver(dof_handler, mapping, particle_handlers, species, domain_data_),
streaming_algorithm(dt,field_solver, particle_handlers)
{};

template<int dim>
inline PICsimulator::Simulator<dim>::Simulator(
    const double &dt_,
    const unsigned int &nt_,
    const species_type &species_,
    const Domain::DomainData<dim> &domain_data_):
dt(dt_),
nt(nt_),
species(std::move(species_)),
n_species(species.n_species()),
grid_refinement(4),
mapping(1), 
dof_handler(triangulation),
particle_handlers(n_species),
domain_data(domain_data_),
collision_handler(this),
field_solver(dof_handler, mapping, particle_handlers, species, domain_data_),
streaming_algorithm(dt,field_solver, particle_handlers)
{};

template<int dim>
inline void PICsimulator::Simulator<dim>::run() {
    LOGTITLE("starting initialization");
    initialize();

    // TODO: add option to not run timers
    Timers::Timer timer;
    Timers::Cumulative_Timer sorting_timer;
    Timers::Cumulative_Timer solver_timer;
    Timers::Cumulative_Timer streaming_timer;
    Timers::Cumulative_Timer collision_timer;
     
    LOGTITLE("starting simulation");
    timer.tic();

    for(unsigned int i = 1; i<=nt; ++i){

        LOG("time step: " << i );

        // update location
        streaming_timer.tic();
        streaming_algorithm.update_location();
        streaming_timer.toc();

        // sort particles into cells
        sorting_timer.tic();
        for(auto & ph: particle_handlers){
            ph.sort_particles_into_subdomains_and_cells();
        }
        sorting_timer.toc();

        // update force field and accelerations
        solver_timer.tic();
        field_solver.run_solver(i);
        solver_timer.toc();

        // update velocity
        streaming_timer.tic();
        streaming_algorithm.update_velocity();
        streaming_timer.toc();

        // streaming_timer.tic();
        // streaming_algorithm.advance(i);
        // streaming_timer.toc();

        // apply collisions
        collision_timer.tic();
        collision_handler.apply_collisions();
        collision_timer.toc();

        #if EXTRA_OUTPUTS
        {
            // to check the kinetic enegies
            double total_kinetic_energy(0.);
            double sum_particles_kinetic_energy(0.);
            velocity_type momentum;
            double sum_mass = 0;
        
            unsigned int it_ph = 0;
            for (auto & ph : particle_handlers) {
                for (auto it = ph.begin(); it!=ph.end(); ++it)
                {
                    velocity_type velocity(get_velocity_from_properties(it));
                    // initialize |v|^2
                    double v2 = velocity[0]*velocity[0]+velocity[1]*velocity[1];

                    // save velocity components
                    if constexpr (dim==2)
                        out_velocities.write_row(
                        {i*dt, static_cast<double>(it_ph), velocity[0], velocity[1]});
                    else {
                        out_velocities.write_row(
                        {i*dt, static_cast<double>(it_ph), velocity[0], velocity[1], velocity[2]});
                        v2 += velocity[2]*velocity[2];  // update v2 if dim==3
                    }

                    // save kinetic energy per particle
                    double ke = 0.5 * species[it_ph].get_mass() * v2;
                    sum_particles_kinetic_energy += ke;
                    momentum += species[it_ph].get_mass()*velocity;
                }// end particles loop
                sum_mass+=ph.n_global_particles()*species[it_ph].get_mass();
                ++it_ph;
            }// end species loop
            
            // compute norm of momentum
            double norm_mom_2 = momentum[0]*momentum[0]+momentum[1]*momentum[1];
            if constexpr (dim>2) norm_mom_2 += momentum[2]*momentum[2];
            total_kinetic_energy = 0.5 * norm_mom_2 / sum_mass;
            
            out_kinetic_energy.write_row(
                {i*dt, total_kinetic_energy, sum_particles_kinetic_energy});
        }
        #endif

        // print data to files
        print_data_to_files(i);

    } // end of time loop

    // printing elapsed times
    {
    double sim_time = timer.toc();

    std::cout << "Simulation completed in    " << sim_time    << " seconds" << std::endl; 
    std::cout << "streaming particles time:  ";
    streaming_timer.print(sim_time);
    std::cout << "solver particles time:     ";
    solver_timer.print(sim_time);
    std::cout << "sorting particles time:    ";
    sorting_timer.print(sim_time);
    std::cout << "collisions time:           ";
    collision_timer.print(sim_time);
    }

};

template<int dim>
inline void PICsimulator::Simulator<dim>::make_grid() {

    dealii::GridGenerator::hyper_rectangle(
        triangulation, 
        domain_data.get_lower_vertex(), 
        domain_data.get_upper_vertex());

    // if PERIODIC_DOMAIN collect periodic faces
    domain_data.modify_triangulation(triangulation);

    triangulation.refine_global(grid_refinement);

    LOG("\n * Grid created * ");
    domain_data.print_data_domain();

    std::ofstream out("outputs/grid.vtk");
    dealii::GridOut     gridout;
    gridout.write_vtk(triangulation, out);

};

template<int dim>
inline void PICsimulator::Simulator<dim>::insert_particles_dummy()
{
    // get upper and lower vertex
    auto upper_vertex = domain_data.get_upper_vertex();
    auto lower_vertex = domain_data.get_lower_vertex();

    for (unsigned int i = 0; i<n_species; ++i) {
        // generate random position for each particle. store positions in a vector
        std::vector<Point<dim>> positions(species.n_particles(i));    
        for(auto & position : positions){
            for(int n = 0; n<dim; ++n){
                position[n] = Random::rnd_uniform(lower_vertex[n], upper_vertex[n]);
            }
        }

        // insert particles by location
        particle_handlers[i].insert_particles(positions);
    }

    // set velocities
    set_initial_velocity();

    // printing message
    LOG("Inserted particles");
};

template<int dim>
inline void PICsimulator::Simulator<dim>::set_initial_velocity()
{
    // initialize velocity 
    Tensor<1, dim> initial_velocity;

    for(unsigned int i = 0; i<n_species; ++i) {
        // for each particle draw all the velocity components and set the velocity of the particle
        for(auto it = particle_handlers[i].begin(); it!=particle_handlers[i].end(); ++it){
            for(int d = 0; d<dim; ++d){
                initial_velocity[d] = 
                    Random::rnd_gaussian(0., species[i].get_a());
            }
            set_velocity(it, initial_velocity);
        }
    }
    return;
};

template <int dim>
inline void PICsimulator::Simulator<dim>::boundary_wall( 
    const typename Particles::ParticleIterator<dim>         &particle,
    const typename Triangulation<dim>::active_cell_iterator &,
    const unsigned int & index_species) 
{
    // get position and velocity of the particle. initialize new velocity variable
    Point<dim> location(particle->get_location());
    Tensor<1, dim> velocity(get_velocity_from_properties(particle));
    Tensor<1, dim> acceleration(get_acceleration(particle));
    std::vector<double> new_prop(2*dim);

    // run out_of_boundaries algorithm. it depends on the type of domain.
    // it will update the location and velocity given.
    domain_data.out_of_boundaries(location, velocity);

    // move the new velocity in the vector form bc the particle handler wants it this way.
    for(int d = 0; d<dim; ++d){
        new_prop[d] = velocity[d];
        new_prop[d+dim] = acceleration[d];
    }

    auto [new_cell, ref_loc] = GridTools::find_active_cell_around_point(
        mapping, dof_handler, location);

    // insert the lost particle 
    particle_handlers[index_species].insert_particle(
        location,
        ref_loc,
        particle->get_id(),
        new_cell,
        new_prop);    
}

template <int dim>
inline void PICsimulator::Simulator<dim>::initialize()
{
    if (initialized)
    {
        std::cerr << "\n============================== WARNING ==============================\n"
        << " Simulation has already been initialized.\n"
        << " The initialization step has been skipped.\n"
        << " Please verify if running the simulation multiple times is intended.\n"
        << "=====================================================================\n";
        return;  
    }

    // initialize seed
    Random::set_seed(seed);
    LOGVAR("seed", seed);

    // initialize particles handlers
    for (unsigned int i = 0; i<n_species; ++i){
        particle_handlers[i].initialize(triangulation, mapping, 2*dim);
        particle_handlers[i].signals.particle_lost.connect(
        [this, i]( const typename Particles::ParticleIterator<dim>    &particle,
                const typename Triangulation<dim>::active_cell_iterator &cell) {
            this->boundary_wall(particle, cell, i);
            }
        );
    }

    LOGVAR("n properties", particle_handlers[0].n_properties_per_particle());

    // initialize grid and particles
    make_grid();
    insert_particles_dummy();

    {
        // compute grid and particles data for printing
        auto n_cells = triangulation.n_active_cells();
        double volume_domain = 0., sum_d = 0., cell_volume_ = 0.;

        for(auto & cell: dof_handler.active_cell_iterators()){
            cell_volume_ = cell->measure();
            volume_domain += cell_volume_;
            sum_d += cell->diameter();
        }

        const double mean_d_cell = sum_d/n_cells;
        const double mean_cell_volume = volume_domain/n_cells;

        // printing data
        LOGVAR("Number of cells", n_cells);
        LOGVAR("Mean diameter of cells", mean_d_cell);
        LOGVAR("Mean cell volume", mean_cell_volume);
        LOGVAR("Domain volume", volume_domain);
        LOGVAR("Timestep length", dt);
        LOGVAR("Number of timesteps", nt);
    }

    // initialize collisions
    collision_handler.initialize();

    // initialize solver
    field_solver.initialize();
    field_solver.initialize_accelerations();

    initialized = true;

    print_data_to_files(0);
    return;
}

template<int dim>
inline void PICsimulator::Simulator<dim>::print_data_to_files(
    const int  & i)
{
    for (unsigned int ind_sp = 0; ind_sp<n_species; ++ind_sp){

        Particles::DataOut<dim> particle_out;

        particle_out.build_patches(particle_handlers[ind_sp]);

        DataOutBase::VtkFlags output_flags;
        output_flags.time                       = dt*i;
        output_flags.cycle                      = i;

        particle_out.set_flags(output_flags);

        std::ofstream output("outputs/part-sp"+
                            Utilities::int_to_string(ind_sp,0)+"-"+
                            Utilities::int_to_string(i, 5) +
                            ".vtu");
        particle_out.write_vtu(output);
    }
}
